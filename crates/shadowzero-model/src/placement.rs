//! Routing counts: how often each (layer, expert) was routed to, recorded from ShadowZero's own runs, and the placement
//! that follows from them (docs/SHADOWZERO_PLAN.md, stage 3: "a placement profile in our own format, learned from ShadowZero's
//! own routing traces").  Nothing here reads another engine's profile.
//!
//! The file, little-endian throughout:
//!
//! ```text
//! b"SHRC"            magic
//! u32 version        1
//! u32 n_layer
//! u32 n_expert
//! u64 tokens         steps recorded (each step routes every layer once)
//! u64 count[n_layer][n_expert]
//! ```

use std::path::Path;

const MAGIC: &[u8; 4] = b"SHRC";
const VERSION: u32 = 1;
const PROFILE_MAGIC: &[u8; 4] = b"SHRP";
const PROFILE_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutingCounts {
    pub n_layer: usize,
    pub n_expert: usize,
    pub tokens: u64,
    /// `count[l * n_expert + e]`
    pub count: Vec<u64>,
}

impl RoutingCounts {
    pub fn new(n_layer: usize, n_expert: usize) -> RoutingCounts {
        RoutingCounts { n_layer, n_expert, tokens: 0, count: vec![0; n_layer * n_expert] }
    }

    pub fn add(&mut self, l: usize, e: usize) {
        self.count[l * self.n_expert + e] += 1;
    }

    /// Adds another recording of the same model shape.
    pub fn merge(&mut self, o: &RoutingCounts) -> Result<(), String> {
        if (o.n_layer, o.n_expert) != (self.n_layer, self.n_expert) {
            return Err(format!("routing counts for {}x{} cannot merge into {}x{}", o.n_layer, o.n_expert,
                               self.n_layer, self.n_expert));
        }
        self.tokens += o.tokens;
        self.count.iter_mut().zip(&o.count).for_each(|(a, b)| *a += b);
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(24 + 8 * self.count.len());
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&VERSION.to_le_bytes());
        b.extend_from_slice(&(self.n_layer as u32).to_le_bytes());
        b.extend_from_slice(&(self.n_expert as u32).to_le_bytes());
        b.extend_from_slice(&self.tokens.to_le_bytes());
        for c in &self.count {
            b.extend_from_slice(&c.to_le_bytes());
        }
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<RoutingCounts, String> {
        if b.len() < 24 || &b[..4] != MAGIC {
            return Err("not a ShadowZero routing-counts file (SHRC)".into());
        }
        let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let version = u32_at(4);
        if version != VERSION {
            return Err(format!("routing counts version {version}, this build reads {VERSION}"));
        }
        let (n_layer, n_expert) = (u32_at(8) as usize, u32_at(12) as usize);
        let tokens = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let n = n_layer * n_expert;
        if b.len() != 24 + 8 * n {
            return Err(format!("routing counts: {} bytes, expected {}", b.len(), 24 + 8 * n));
        }
        let count = b[24..].chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(RoutingCounts { n_layer, n_expert, tokens, count })
    }

    pub fn load(path: &Path) -> Result<RoutingCounts, String> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        std::fs::write(path, self.to_bytes()).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Every (layer, expert), most routed first; ties (and every expert of a file with no counts) in layer-major,
    /// expert-minor order, so the ranking is deterministic.
    pub fn ranked(&self) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = (0..self.n_layer).flat_map(|l| (0..self.n_expert).map(move |e| (l, e))).collect();
        v.sort_by_key(|&(l, e)| (std::cmp::Reverse(self.count[l * self.n_expert + e]), l, e));
        v
    }
}

/// With no recording: every layer gets the same share, expert 0 of every layer first, then expert 1, and so on.  An
/// arbitrary choice (no expert is known to be hotter than another), deterministic so runs are comparable.
pub fn uniform_order(n_layer: usize, n_expert: usize) -> Vec<(usize, usize)> {
    (0..n_expert).flat_map(|e| (0..n_layer).map(move |l| (l, e))).collect()
}

/// Decaying dual-timescale long-EMA routing profile persisted across runs (`SHRP` v1).
#[derive(Debug, Clone, PartialEq)]
pub struct RoutingProfile {
    pub n_layer: usize,
    pub n_expert: usize,
    pub decode_tokens: u64,
    /// `long_ema[l * n_expert + e]`
    pub long_ema: Vec<f32>,
}

impl RoutingProfile {
    pub fn new(n_layer: usize, n_expert: usize) -> Self {
        Self {
            n_layer,
            n_expert,
            decode_tokens: 0,
            long_ema: vec![0.0; n_layer * n_expert],
        }
    }

    pub fn from_counts(rc: &RoutingCounts) -> Self {
        Self {
            n_layer: rc.n_layer,
            n_expert: rc.n_expert,
            decode_tokens: rc.tokens,
            long_ema: rc.count.iter().map(|&c| c as f32).collect(),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(24 + 4 * self.long_ema.len());
        b.extend_from_slice(PROFILE_MAGIC);
        b.extend_from_slice(&PROFILE_VERSION.to_le_bytes());
        b.extend_from_slice(&(self.n_layer as u32).to_le_bytes());
        b.extend_from_slice(&(self.n_expert as u32).to_le_bytes());
        b.extend_from_slice(&self.decode_tokens.to_le_bytes());
        for &v in &self.long_ema {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 24 || &b[..4] != PROFILE_MAGIC {
            return Err("not a ShadowZero routing profile (SHRP)".into());
        }
        let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let version = u32_at(4);
        if version != PROFILE_VERSION {
            return Err(format!("routing profile version {version}, this build reads {PROFILE_VERSION}"));
        }
        let (n_layer, n_expert) = (u32_at(8) as usize, u32_at(12) as usize);
        let decode_tokens = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let n = n_layer * n_expert;
        if b.len() != 24 + 4 * n {
            return Err(format!("routing profile: {} bytes, expected {}", b.len(), 24 + 4 * n));
        }
        let long_ema = b[24..].as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        Ok(Self { n_layer, n_expert, decode_tokens, long_ema })
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        Self::from_bytes(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let tmp = path.with_extension("shrp.tmp");
        std::fs::write(&tmp, self.to_bytes()).map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })
    }

    /// Merges `[layer_range.start..layer_range.end)` from `other` into `self` without touching other layers.
    pub fn merge_layers(&mut self, other: &RoutingProfile, layer_range: std::ops::Range<usize>) -> Result<(), String> {
        if (other.n_layer, other.n_expert) != (self.n_layer, self.n_expert) {
            return Err(format!(
                "routing profile {}x{} cannot merge into {}x{}",
                other.n_layer, other.n_expert, self.n_layer, self.n_expert
            ));
        }
        let ne = self.n_expert;
        for l in layer_range.start.min(self.n_layer)..layer_range.end.min(self.n_layer) {
            let r = l * ne..(l + 1) * ne;
            self.long_ema[r.clone()].copy_from_slice(&other.long_ema[r]);
        }
        self.decode_tokens = self.decode_tokens.max(other.decode_tokens);
        Ok(())
    }

    /// Every `(layer, expert)`, hottest `long_ema` first with deterministic `(l, e)` tie-break.
    pub fn ranked(&self) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = (0..self.n_layer).flat_map(|l| (0..self.n_expert).map(move |e| (l, e))).collect();
        v.sort_by(|&(la, ea), &(lb, eb)| {
            self.long_ema[lb * self.n_expert + eb]
                .total_cmp(&self.long_ema[la * self.n_expert + ea])
                .then_with(|| la.cmp(&lb))
                .then_with(|| ea.cmp(&eb))
        });
        v
    }
}

/// Unified loader result for `--placement` / `--auto-profile` supporting both static `SHRC` and EMA `SHRP`.
pub struct LoadedPlacement {
    pub order: Vec<(usize, usize)>,
    pub long_ema: Option<Vec<f32>>,
    pub tokens: u64,
    pub is_profile: bool,
}

impl RoutingCounts {
    /// Loads either an `SHRC` count file or an `SHRP` profile file, returning ranked `(layer, expert)` order and optional `long_ema`.
    pub fn load_any_order(path: &Path) -> Result<LoadedPlacement, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if b.starts_with(PROFILE_MAGIC) {
            let p = RoutingProfile::from_bytes(&b)?;
            let order = p.ranked();
            return Ok(LoadedPlacement { order, long_ema: Some(p.long_ema), tokens: p.decode_tokens, is_profile: true });
        }
        let rc = Self::from_bytes(&b)?;
        let long_ema = rc.count.iter().map(|&c| c as f32).collect();
        Ok(LoadedPlacement { order: rc.ranked(), long_ema: Some(long_ema), tokens: rc.tokens, is_profile: false })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_merges() {
        let mut a = RoutingCounts::new(3, 4);
        a.tokens = 2;
        a.add(1, 2);
        a.add(1, 2);
        a.add(0, 3);
        let b = RoutingCounts::from_bytes(&a.to_bytes()).unwrap();
        assert_eq!(a, b);
        let mut c = a.clone();
        c.merge(&b).unwrap();
        assert_eq!(c.tokens, 4);
        assert_eq!(c.count[6], 4);
        assert!(c.merge(&RoutingCounts::new(2, 4)).is_err());
    }

    #[test]
    fn rejects_bad_files() {
        assert!(RoutingCounts::from_bytes(b"GGUF\0\0\0\0").is_err());
        let mut b = RoutingCounts::new(2, 2).to_bytes();
        b.pop();
        assert!(RoutingCounts::from_bytes(&b).is_err());
        assert!(RoutingProfile::from_bytes(b"SHRC\0\0\0\0").is_err());
    }

    #[test]
    fn ranks_hottest_first_then_by_position() {
        let mut a = RoutingCounts::new(2, 3);
        a.add(1, 1);
        a.add(1, 1);
        a.add(0, 2);
        assert_eq!(a.ranked(), vec![(1, 1), (0, 2), (0, 0), (0, 1), (1, 0), (1, 2)]);
        assert_eq!(uniform_order(2, 2), vec![(0, 0), (1, 0), (0, 1), (1, 1)]);
    }

    #[test]
    fn profile_round_trips_merges_and_ranks() {
        let mut a = RoutingCounts::new(2, 3);
        a.tokens = 15;
        a.add(1, 1);
        a.add(1, 1);
        a.add(0, 2);
        let p = RoutingProfile::from_counts(&a);
        let p2 = RoutingProfile::from_bytes(&p.to_bytes()).unwrap();
        assert_eq!(p, p2);
        assert_eq!(p2.ranked(), a.ranked());

        let mut dst = RoutingProfile::new(2, 3);
        dst.long_ema[0] = 9.0;
        let mut src = RoutingProfile::new(2, 3);
        src.decode_tokens = 40;
        src.long_ema[4] = 5.0; // layer 1, expert 1
        dst.merge_layers(&src, 1..2).unwrap();
        assert_eq!(dst.long_ema[0], 9.0);
        assert_eq!(dst.long_ema[4], 5.0);
        assert_eq!(dst.decode_tokens, 40);

        let dir = std::env::temp_dir().join(format!("sz_shrp_test_{}", std::process::id()));
        let path = dir.join("test.shrp");
        dst.save_atomic(&path).unwrap();
        let loaded = RoutingCounts::load_any_order(&path).unwrap();
        assert!(loaded.is_profile);
        assert_eq!(loaded.tokens, 40);
        assert_eq!(loaded.order[0], (0, 0));
        assert_eq!(loaded.order[1], (1, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
