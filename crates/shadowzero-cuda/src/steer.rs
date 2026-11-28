//! Opt-in residual-stream trace (`SZTR`) and additive steering (`SZST`) hooks for `GpuSession`.
//! Zero VRAM and zero dispatch overhead unless `SHADOWZERO_STEER` or `SHADOWZERO_TRACE_RES` is set.

use crate::driver::{Context, DeviceBuffer};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const STEER_MAGIC: [u8; 4] = *b"SZST";
const TRACE_MAGIC: [u8; 4] = *b"SZTR";
const FORMAT_VER: u32 = 1;
const DEFAULT_TRACE_LAYERS: [usize; 5] = [5, 15, 25, 35, 45];

/// Parsed binary steering specification (`SZST` v1).
#[derive(Debug, Clone, PartialEq)]
pub struct SteerSpec {
    pub hidden: usize,
    pub entries: Vec<(usize, f32, Vec<f32>)>,
}

impl SteerSpec {
    pub fn load(path: &Path, expected_hidden: usize) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("steer load {}: {e}", path.display()))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| format!("steer read {}: {e}", path.display()))?;
        Self::from_bytes(&buf, expected_hidden)
    }

    pub fn from_bytes(buf: &[u8], expected_hidden: usize) -> Result<Self, String> {
        if buf.len() < 16 {
            return Err("SZST file too short (< 16 bytes)".into());
        }
        if buf[0..4] != STEER_MAGIC {
            return Err("bad SZST magic".into());
        }
        let u32_at = |off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let ver = u32_at(4);
        if ver != FORMAT_VER {
            return Err(format!("unsupported SZST version {ver}"));
        }
        let hidden = u32_at(8) as usize;
        if hidden == 0 || (expected_hidden != 0 && hidden != expected_hidden) {
            return Err(format!("SZST hidden mismatch: file has {hidden}, expected {expected_hidden}"));
        }
        let count = u32_at(12) as usize;
        let rec_bytes = 8usize
            .checked_add(hidden.checked_mul(4).ok_or("SZST hidden overflow")?)
            .ok_or("SZST record size overflow")?;
        let need = 16usize
            .checked_add(count.checked_mul(rec_bytes).ok_or("SZST size overflow")?)
            .ok_or("SZST total size overflow")?;
        if buf.len() != need {
            return Err(format!("SZST byte length mismatch: got {}, expected {need}", buf.len()));
        }
        let mut entries = Vec::with_capacity(count);
        for idx in 0..count {
            let base = 16 + idx * rec_bytes;
            let layer = u32_at(base) as usize;
            let scale = f32::from_le_bytes(buf[base + 4..base + 8].try_into().unwrap());
            if !scale.is_finite() {
                return Err(format!("SZST entry {idx} has non-finite scale"));
            }
            let mut vec = Vec::with_capacity(hidden);
            for c in buf[base + 8..base + rec_bytes].as_chunks::<4>().0 {
                let v = f32::from_le_bytes(*c);
                if !v.is_finite() {
                    return Err(format!("SZST entry {idx} has non-finite weight"));
                }
                vec.push(v);
            }
            entries.push((layer, scale, vec));
        }
        Ok(Self { hidden, entries })
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut f = File::create(path).map_err(|e| format!("steer create {}: {e}", path.display()))?;
        f.write_all(&self.to_bytes()?).map_err(|e| format!("steer write {}: {e}", path.display()))
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        if self.hidden == 0 {
            return Err("SZST hidden must be > 0".into());
        }
        let mut out = Vec::with_capacity(16 + self.entries.len() * (8 + self.hidden * 4));
        out.extend_from_slice(&STEER_MAGIC);
        out.extend_from_slice(&FORMAT_VER.to_le_bytes());
        out.extend_from_slice(&(self.hidden as u32).to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for (idx, (layer, scale, vec)) in self.entries.iter().enumerate() {
            if vec.len() != self.hidden {
                return Err(format!("SZST entry {idx} length {} != hidden {}", vec.len(), self.hidden));
            }
            if !scale.is_finite() || vec.iter().any(|v| !v.is_finite()) {
                return Err(format!("SZST entry {idx} contains non-finite float"));
            }
            out.extend_from_slice(&(*layer as u32).to_le_bytes());
            out.extend_from_slice(&scale.to_le_bytes());
            for &v in vec {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(out)
    }
}

/// Binary residual stream trace writer (`SZTR` v1).
pub struct TraceWriter {
    file: File,
    hidden: usize,
}

impl TraceWriter {
    pub fn create(path: &Path, hidden: usize) -> Result<Self, String> {
        if hidden == 0 {
            return Err("SZTR hidden must be > 0".into());
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("trace mkdir {}: {e}", parent.display()))?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .map_err(|e| format!("trace create {}: {e}", path.display()))?;
        file.write_all(&TRACE_MAGIC).and_then(|_| file.write_all(&FORMAT_VER.to_le_bytes())).and_then(|_| file.write_all(&(hidden as u32).to_le_bytes()))
            .map_err(|e| format!("trace header {}: {e}", path.display()))?;
        Ok(Self { file, hidden })
    }

    pub fn append(&mut self, layer: usize, pos: usize, row: &[f32]) -> Result<(), String> {
        if row.len() != self.hidden {
            return Err(format!("SZTR row len {} != hidden {}", row.len(), self.hidden));
        }
        let mut buf = Vec::with_capacity(8 + self.hidden * 4);
        buf.extend_from_slice(&(layer as u32).to_le_bytes());
        buf.extend_from_slice(&(pos as u32).to_le_bytes());
        for &v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.file.write_all(&buf).map_err(|e| format!("trace append: {e}"))
    }
}

/// Read an `SZTR` trace file into `(hidden, Vec<(layer, pos, vec)>)`.
pub fn read_trace(path: &Path) -> Result<(usize, Vec<(usize, usize, Vec<f32>)>), String> {
    let mut f = File::open(path).map_err(|e| format!("trace open {}: {e}", path.display()))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).map_err(|e| format!("trace read {}: {e}", path.display()))?;
    if buf.len() < 12 || buf[0..4] != TRACE_MAGIC {
        return Err("invalid SZTR header".into());
    }
    let ver = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    if ver != FORMAT_VER {
        return Err(format!("unsupported SZTR version {ver}"));
    }
    let hidden = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
    if hidden == 0 {
        return Err("SZTR hidden == 0".into());
    }
    let rec_bytes = 8 + hidden * 4;
    if !(buf.len() - 12).is_multiple_of(rec_bytes) {
        return Err("SZTR truncated record".into());
    }
    let n = (buf.len() - 12) / rec_bytes;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let base = 12 + i * rec_bytes;
        let layer = u32::from_le_bytes(buf[base..base + 4].try_into().unwrap()) as usize;
        let pos = u32::from_le_bytes(buf[base + 4..base + 8].try_into().unwrap()) as usize;
        let vec = buf[base + 8..base + rec_bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        out.push((layer, pos, vec));
    }
    Ok((hidden, out))
}

/// Active GPU residual trace + steering hook for a single `GpuSession` stage.
pub struct ResidualHook<'c> {
    pub hidden: usize,
    steer: HashMap<usize, (DeviceBuffer<'c>, f32)>,
    trace_layers: HashSet<usize>,
    pub trace_buf: Option<(DeviceBuffer<'c>, usize)>,
    pub trace_out: Option<TraceWriter>,
}

fn trace_path_for_stage(base: &Path, layers: (usize, usize)) -> PathBuf {
    if layers.0 == 0 {
        base.to_path_buf()
    } else {
        let mut os = base.as_os_str().to_os_string();
        os.push(".stage1");
        PathBuf::from(os)
    }
}

impl<'c> ResidualHook<'c> {
    pub fn from_env(ctx: &'c Context, hidden: usize, layers: (usize, usize)) -> Result<Option<Self>, String> {
        let steer_path = std::env::var("SHADOWZERO_STEER").ok().filter(|s| !s.trim().is_empty());
        let trace_path = std::env::var("SHADOWZERO_TRACE_RES").ok().filter(|s| !s.trim().is_empty());
        if steer_path.is_none() && trace_path.is_none() {
            return Ok(None);
        }

        let mut steer = HashMap::new();
        if let Some(sp) = steer_path {
            let alpha: f32 = std::env::var("SHADOWZERO_STEER_ALPHA")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1.0);
            if !alpha.is_finite() {
                return Err("SHADOWZERO_STEER_ALPHA must be finite".into());
            }
            let spec = SteerSpec::load(Path::new(&sp), hidden)?;
            for (layer, scale, vec) in spec.entries {
                if layer >= layers.0 && layer < layers.1 {
                    let bytes: Vec<u8> = vec.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let db = ctx.alloc(bytes.len()).map_err(|e| e.to_string())?;
                    db.upload(&bytes).map_err(|e| e.to_string())?;
                    steer.insert(layer, (db, scale * alpha));
                }
            }
            if !steer.is_empty() {
                eprintln!(
                    "steer: loaded {} active layer(s) in {}..{} (alpha={alpha:.3}) from {sp}",
                    steer.len(),
                    layers.0,
                    layers.1
                );
            }
        }

        let mut trace_layers = HashSet::new();
        let mut trace_out = None;
        if let Some(tp) = trace_path {
            let layer_spec = std::env::var("SHADOWZERO_TRACE_LAYERS").ok();
            let chosen: Vec<usize> = match layer_spec.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some("all") => (layers.0..layers.1).collect(),
                Some(s) => s
                    .split(',')
                    .map(|p| p.trim().parse::<usize>().map_err(|_| format!("bad SHADOWZERO_TRACE_LAYERS entry: {p:?}")))
                    .collect::<Result<Vec<_>, _>>()?,
                None => DEFAULT_TRACE_LAYERS.to_vec(),
            };
            for l in chosen {
                if l >= layers.0 && l < layers.1 {
                    trace_layers.insert(l);
                }
            }
            if !trace_layers.is_empty() {
                let stage_path = trace_path_for_stage(Path::new(&tp), layers);
                trace_out = Some(TraceWriter::create(&stage_path, hidden)?);
                eprintln!(
                    "trace_res: recording {} layer(s) in {}..{} to {}",
                    trace_layers.len(),
                    layers.0,
                    layers.1,
                    stage_path.display()
                );
            }
        }

        if steer.is_empty() && trace_out.is_none() {
            return Ok(None);
        }
        Ok(Some(Self { hidden, steer, trace_layers, trace_buf: None, trace_out }))
    }

    #[inline]
    pub fn traces(&self, layer: usize) -> bool {
        self.trace_layers.contains(&layer) && self.trace_out.is_some()
    }

    #[inline]
    pub fn steer_for(&self, layer: usize) -> Option<(u64, f32)> {
        self.steer.get(&layer).map(|(b, s)| (b.ptr, *s))
    }

    pub fn ensure_trace_buf(&mut self, ctx: &'c Context, rows: usize) -> Result<u64, String> {
        let need_floats = rows.max(1) * self.hidden;
        let need_bytes = need_floats * 4;
        if self.trace_buf.as_ref().is_none_or(|(_, cap)| *cap < need_bytes) {
            let db = ctx.alloc(need_bytes).map_err(|e| e.to_string())?;
            self.trace_buf = Some((db, need_bytes));
        }
        Ok(self.trace_buf.as_ref().unwrap().0.ptr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn szst_roundtrip_and_validation() {
        let dir = std::env::temp_dir().join(format!("sz_steer_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ok.szst");
        let spec = SteerSpec {
            hidden: 4,
            entries: vec![(12, 0.75, vec![1.0, -2.5, 0.25, 0.0]), (24, -1.0, vec![0.1, 0.2, 0.3, 0.4])],
        };
        spec.save(&path).unwrap();
        let back = SteerSpec::load(&path, 4).unwrap();
        assert_eq!(back, spec);
        assert!(SteerSpec::load(&path, 8).is_err(), "hidden dim mismatch must error");

        let bad_nan = SteerSpec { hidden: 2, entries: vec![(0, f32::NAN, vec![1.0, 2.0])] };
        assert!(bad_nan.to_bytes().is_err(), "NaN scale must fail");

        let mut corrupt = spec.to_bytes().unwrap();
        corrupt[0] = b'X';
        assert!(SteerSpec::from_bytes(&corrupt, 4).is_err(), "bad magic must fail");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sztr_roundtrip_and_stage_path() {
        let dir = std::env::temp_dir().join(format!("sz_trace_test_{}", std::process::id()));
        let path = dir.join("run.sztr");
        {
            let mut w = TraceWriter::create(&path, 3).unwrap();
            w.append(5, 0, &[1.0, 2.0, 3.0]).unwrap();
            w.append(15, 7, &[-1.5, 0.5, 4.25]).unwrap();
        }
        let (h, recs) = read_trace(&path).unwrap();
        assert_eq!(h, 3);
        assert_eq!(recs, vec![(5, 0, vec![1.0, 2.0, 3.0]), (15, 7, vec![-1.5, 0.5, 4.25])]);
        assert_eq!(trace_path_for_stage(Path::new("out.sztr"), (0, 24)), PathBuf::from("out.sztr"));
        assert_eq!(trace_path_for_stage(Path::new("out.sztr"), (24, 48)), PathBuf::from("out.sztr.stage1"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
