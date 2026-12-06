//! A persistent, OS-cached tier of DECODED PLE rows (STATUS 295, Engram lever #1 of [[Engram research vs our PLE]]).
//!
//! The RAM row cache (`forward::PleCache`) dies with the server process, so every fresh load re-reads scattered
//! 20,482-byte rows out of the 24.4 GiB n-gram table and unpacks them again: the multi-turn probe measured
//! 1.7-2.3 s of gather per turn and the cold-prompt bimodality (STATUS 283/290).  DeepSeek's Engram deployment
//! and vLLM's `disk_offload` instead keep a small hot file of already-processed entries and lean on the OS page
//! cache to hold it across restarts - a few hundred MB stays resident where 24 GiB cannot.
//!
//! This is that tier: one 16-byte header + the decoded f32 row per slot, `slot = row % cap` in a sparse file
//! (holes read back as zeros, so an unwritten slot fails the header check = a miss).  The file lives next to
//! the model (fallback `%LOCALAPPDATA%\ShadowZero\ple-hot\`), is named by a fingerprint of the model directory
//! and the n-gram table geometry, and a stale file simply misses every slot - it is never deleted.  Decoded rows
//! are written by a background thread (sorted, consecutive slots coalesced into runs) so the write cost never
//! lands on the join path.  Opt-in for now: `SHADOWZERO_PLE_HOT=1` (EXL3 checkpoints only; a stored row is
//! bit-identical to a fresh decode of the same table, so `--exact` is unaffected either way).

use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;

/// Bytes of the per-slot header: the model fingerprint and the row id the payload belongs to.
const HEADER: usize = 16;

/// One queued write batch: (slot, row id, decoded row).
type Batch = Vec<(u64, i64, Vec<f32>)>;

pub struct Hot {
    /// Reads go through a pool of its own: Windows serializes I/O on one synchronous handle, so each
    /// worker opens the hot file itself (`readpool.rs` header comment, stage 3).
    pool: crate::readpool::ReadPool,
    /// Slots in the tier; the file is this many slots long (sparse).
    cap: u64,
    /// Bytes per slot: `HEADER + dim * 4`.
    slot: usize,
    /// Fingerprint of this model + table geometry, checked in every slot header.
    fp: u64,
    tx: Sender<Batch>,
    /// Rows queued but not yet written; batches past this cap are dropped (the tier is best-effort).
    pending: Arc<AtomicUsize>,
}

/// FNV-1a over the model directory and the n-gram geometry: a different model or a re-quantized table
/// gets a different fingerprint, so its slots never read as ours.
fn fingerprint(dir: &Path, shards: u64, rows_per_shard: u64, bits: u64, dim: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |b: &[u8]| {
        for x in b {
            h ^= *x as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    };
    mix(dir.to_string_lossy().as_bytes());
    for v in [shards, rows_per_shard, bits, dim] {
        mix(&v.to_le_bytes());
    }
    h
}

impl Hot {
    /// Open (or create) the hot tier for an EXL3 n-gram table.  `None` when the file can be neither
    /// created in the model directory nor in the local fallback (then the model just runs without it).
    pub fn open(dir: &Path, shards: usize, rows_per_shard: u64, bits: u64, dim: usize) -> Option<Arc<Hot>> {
        let cap: u64 = std::env::var("SHADOWZERO_PLE_HOT_ROWS").ok().and_then(|v| v.parse().ok())
            .filter(|&n: &u64| n >= 1024).unwrap_or(262_144);
        let slot = HEADER + dim * 4;
        let fp = fingerprint(dir, shards as u64, rows_per_shard, bits, dim as u64);
        let name = format!("ple_hot_{fp:016x}.bin");
        let mut path = dir.join(&name);
        let f = match OpenOptions::new().read(true).write(true).create(true).open(&path) {
            Ok(f) => f,
            Err(_) => {
                let alt = PathBuf::from(std::env::var("LOCALAPPDATA").unwrap_or_else(|_| ".".into()))
                    .join("ShadowZero").join("ple-hot").join(&name);
                let _ = std::fs::create_dir_all(alt.parent()?);
                match OpenOptions::new().read(true).write(true).create(true).open(&alt) {
                    Ok(f) => { path = alt; f }
                    Err(_) => return None,
                }
            }
        };
        // A sparse file of the full size: unwritten slots are zero runs that read back as a header mismatch
        // (a miss), so no read ever ends at an EOF and one read per slot always lands in range.
        let want = cap as u64 * slot as u64;
        if f.metadata().map(|m| m.len() < want).unwrap_or(true) {
            let _ = f.set_len(want);
        }
        let pool = crate::readpool::ReadPool::new(std::slice::from_ref(&path), 4).ok()?;
        let (tx, rx) = channel::<Batch>();
        let pending = Arc::new(AtomicUsize::new(0));
        let wp = pending.clone();
        let wpath = path;
        std::thread::Builder::new().name("shadow-ple-hot".into()).spawn(move || {
            // The writer owns its handle; batches are sorted so neighbouring slots go out in one seek
            // each (a prompt's rows are scattered, but the tier is ~168 MB so many slots repeat).
            let mut f = match OpenOptions::new().read(true).write(true).open(&wpath) {
                Ok(f) => f,
                Err(_) => return,
            };
            let mut held: Batch = Vec::new();
            let mut open = true;
            while open {
                match rx.recv_timeout(std::time::Duration::from_millis(250)) {
                    Ok(mut b) => {
                        wp.fetch_sub(b.len(), Ordering::Relaxed);
                        held.append(&mut b);
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => open = false,
                }
                if held.len() >= 8192 || (!held.is_empty() && !open) {
                    held.sort_unstable_by_key(|b| b.0);
                    held.dedup_by_key(|b| b.0);
                    let mut i = 0;
                    while i < held.len() {
                        let s0 = held[i].0;
                        let mut e = i + 1;
                        while e < held.len() && held[e].0 == s0 + (e - i) as u64 * slot as u64 {
                            e += 1;
                        }
                        let mut buf: Vec<u8> = Vec::with_capacity((e - i) * slot);
                        for (_, row_id, v) in &held[i..e] {
                            buf.extend_from_slice(&fp.to_le_bytes());
                            buf.extend_from_slice(&row_id.to_le_bytes());
                            for x in v {
                                buf.extend_from_slice(&x.to_le_bytes());
                            }
                        }
                        if f.seek(SeekFrom::Start(s0)).is_ok() {
                            let _ = f.write_all(&buf);
                        }
                        i = e;
                    }
                    held.clear();
                }
            }
        }).ok()?;
        Some(Arc::new(Hot { pool, cap, slot, fp, tx, pending }))
    }

    fn slot_off(&self, row: i64) -> u64 {
        (row.rem_euclid(self.cap as i64) as u64) * self.slot as u64
    }

    /// Read every `rows` slot in parallel through the pool; return the ones whose header matches
    /// (fingerprint AND the stored row id - a slot collision from two rows sharing `row % cap` misses).
    /// A pool error counts as "no hits": the caller then reads the raw table.
    pub fn read_rows(&self, rows: &[i64]) -> Vec<(i64, Vec<f32>)> {
        let n = rows.len();
        let mut bufs: Vec<Vec<u8>> = vec![vec![0u8; self.slot]; n];
        let mut jobs: Vec<(usize, u64, &mut [u8])> = rows.iter().zip(bufs.iter_mut())
            .map(|(&r, b)| (0usize, self.slot_off(r), b.as_mut_slice())).collect();
        if self.pool.read_many(&mut jobs).is_err() {
            return Vec::new();
        }
        let mut hits = Vec::new();
        for (&row, b) in rows.iter().zip(bufs.iter()) {
            if u64::from_le_bytes(b[..8].try_into().unwrap()) == self.fp
                && i64::from_le_bytes(b[8..16].try_into().unwrap()) == row
            {
                let dim = (self.slot - HEADER) / 4;
                let mut v = vec![0f32; dim];
                for (i, chunk) in v.iter_mut().zip(b[HEADER..].chunks_exact(4)) {
                    *i = f32::from_le_bytes(chunk.try_into().unwrap());
                }
                hits.push((row, v));
            }
        }
        hits
    }

    /// Queue freshly decoded rows for the background writer; drops the batch when the backlog is long
    /// (the tier is a cache, never a bottleneck on the join path).
    pub fn queue(&self, rows: impl IntoIterator<Item = (i64, Vec<f32>)>) {
        let mut b: Batch = Vec::new();
        for (row, v) in rows {
            b.push((self.slot_off(row), row, v));
        }
        if b.is_empty() {
            return;
        }
        let n = b.len();
        if self.pending.fetch_add(n, Ordering::Relaxed) + n > 131_072 {
            self.pending.fetch_sub(n, Ordering::Relaxed);
            return;
        }
        if self.tx.send(b).is_err() {
            self.pending.fetch_sub(n, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round trip through the real file: queue one full flush batch, wait for the writer, read the
    /// slots back - and check a colliding row id misses. Guards the STATUS 295 writer-offset fix.
    #[test]
    fn hot_round_trip() {
        let dir = std::env::temp_dir().join(format!("plehot_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::env::set_var("SHADOWZERO_PLE_HOT_ROWS", "8192");
        let dim = 4usize;
        let hot = Hot::open(&dir, 128, 2_500_012, 3, dim).expect("open");
        let cap = hot.cap as i64;
        // One flush batch: every row 0..cap has its own slot (row % cap == row), so dedup cannot
        // pick an arbitrary collision and the test is deterministic.
        let batch: Vec<(i64, Vec<f32>)> = (0..cap).map(|r| (r, vec![r as f32; dim])).collect();
        hot.queue(batch);
        // The writer flushes on the next 250 ms tick; poll for the hits for up to 5 s.
        let rows: Vec<i64> = (0..cap).collect();
        let mut hits = Vec::new();
        for _ in 0..20 {
            hits = hot.read_rows(&rows);
            if hits.len() as i64 == cap {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        assert_eq!(hits.len() as i64, cap, "only {} of {} slots hit", hits.len(), cap);
        for (row, v) in &hits {
            assert_eq!(v, &vec![*row as f32; dim], "row {row} payload wrong");
        }
        // A row sharing a slot with a stored row but a different id must miss (header row-id check).
        let probe = vec![cap]; // slot 0 again: holds row 0, probe id is cap
        assert!(hot.read_rows(&probe).is_empty(), "collision probe should miss");
        drop(hot);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
