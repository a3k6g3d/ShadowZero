//! Token sampling for the reply: temperature, top-k, top-p, min-p, repetition / presence / frequency penalties, a seed.
//!
//! **How it composes with speculative decoding.**  The token drawn at output position `pos` is a pure function of
//! (the logits at that position, the tokens generated so far, the seed, `pos`): the random number comes from a
//! counter-based generator keyed by `(seed, pos)`, not from a stream.  Checking a drafted token is therefore "draw the
//! token the target would have drawn at this position, and accept the draft if it is that token" - for a drafter that
//! proposes one token with no probabilities (every drafter here) that is exactly speculative sampling's acceptance, and
//! the reply is the one a non-speculative run would give with the same seed whenever the logits agree (they agree bit
//! for bit in `--exact`, and to the fast mode's usual noise otherwise).
//!
//! No sampling parameters in a request means greedy (`argmax`), as before: the benchmarks, `--exact` and every client that
//! sends nothing keep their old behaviour.  `SHADOWZERO_DEFAULT_SAMPLING=model` makes the model's recommended values the default
//! for requests that carry no `temperature` (the chat page always sends its own).

/// What a request asked for.  `None` fields take the default of the mode (`Sampling::resolve`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    /// llama.cpp's multiplicative repeat penalty (1.0 = off); `repetition_penalty` in the request.
    pub repeat_penalty: Option<f32>,
    /// OpenAI's additive penalties (0.0 = off).
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub seed: Option<u64>,
}

/// The values the Qwen3 family recommends (and the GGUF's `general.sampling.*` carries): temperature 1.0, top-k 20, top-p 0.95.
pub const MODEL_TEMP: f32 = 1.0;
pub const MODEL_TOP_K: usize = 20;
pub const MODEL_TOP_P: f32 = 0.95;

/// How many of the latest generated tokens the penalties look at.
const PENALTY_WINDOW: usize = 512;

/// A resolved sampler for one reply.
#[derive(Debug, Clone)]
pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
    scratch: Vec<f32>,
    cand_buf: Vec<(f32, u32)>,
    prob_buf: Vec<f64>,
    target_buf: Vec<(u32, f64)>,
    res_buf: Vec<(u32, f64)>,
}

impl Sampling {
    pub fn is_empty(&self) -> bool {
        *self == Sampling::default()
    }

    /// The sampler for a request, or `None` for greedy: `temperature` 0 (or anything that is not a finite positive number), or no
    /// sampling parameter at all and no `model_default`.
    pub fn resolve(&self, model_default: bool, fallback_seed: u64) -> Option<Sampler> {
        let temp = match self.temperature {
            Some(t) => t,
            None if model_default || !self.is_empty() => MODEL_TEMP,
            None => return None,
        };
        if !temp.is_finite() || temp <= 0.0 {
            return None;
        }
        let top_k = self.top_k.unwrap_or(MODEL_TOP_K);
        Some(Sampler {
            temperature: temp,
            top_k: if top_k == 0 { usize::MAX } else { top_k },
            top_p: self.top_p.filter(|p| p.is_finite()).unwrap_or(MODEL_TOP_P).clamp(0.0, 1.0),
            min_p: self.min_p.filter(|p| p.is_finite()).unwrap_or(0.0).clamp(0.0, 1.0),
            repeat_penalty: self.repeat_penalty.filter(|p| p.is_finite() && *p > 0.0).unwrap_or(1.0),
            presence_penalty: self.presence_penalty.filter(|p| p.is_finite()).unwrap_or(0.0),
            frequency_penalty: self.frequency_penalty.filter(|p| p.is_finite()).unwrap_or(0.0),
            seed: self.seed.unwrap_or(fallback_seed),
            scratch: Vec::new(),
            cand_buf: Vec::with_capacity(64),
            prob_buf: Vec::with_capacity(64),
            target_buf: Vec::with_capacity(64),
            res_buf: Vec::with_capacity(64),
        })
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// A uniform number in [0, 1) from (seed, position).
fn uniform(seed: u64, pos: usize) -> f64 {
    let bits = splitmix64(splitmix64(seed) ^ (pos as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    (bits >> 11) as f64 / (1u64 << 53) as f64
}

fn uniform_tagged(seed: u64, pos: usize, tag: u64) -> f64 {
    let bits = splitmix64(splitmix64(seed) ^ (pos as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ tag);
    (bits >> 11) as f64 / (1u64 << 53) as f64
}

/// How many of a row's largest logits the device hands over (`GpuSession::step_batch_verify_top`).
pub const TOP_CANDIDATES: usize = 64;

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

impl Sampler {
    fn collect_cand(&mut self, logits: &[f32], generated: &[u32]) -> Option<f32> {
        let penalised = self.repeat_penalty != 1.0 || self.presence_penalty != 0.0 || self.frequency_penalty != 0.0;
        let src: &[f32] = if penalised && !generated.is_empty() {
            self.scratch.clear();
            self.scratch.extend_from_slice(logits);
            let window = &generated[generated.len().saturating_sub(PENALTY_WINDOW)..];
            // a token's count in the window, once each (the window is short: sort a copy)
            let mut w: Vec<u32> = window.to_vec();
            w.sort_unstable();
            let mut i = 0;
            while i < w.len() {
                let t = w[i] as usize;
                let mut j = i;
                while j < w.len() && w[j] == w[i] {
                    j += 1;
                }
                let count = (j - i) as f32;
                if let Some(l) = self.scratch.get_mut(t) {
                    if self.repeat_penalty != 1.0 {
                        *l = if *l > 0.0 { *l / self.repeat_penalty } else { *l * self.repeat_penalty };
                    }
                    *l -= self.frequency_penalty * count + self.presence_penalty;
                }
                i = j;
            }
            &self.scratch
        } else {
            logits
        };
        let max = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return None;
        }
        // candidates: everything within 18 temperatures of the best (a probability under 2e-8 of it); a vocabulary of 250k
        // is not sorted for that
        let cut = max - 18.0 * self.temperature;
        self.cand_buf.clear();
        for (i, &x) in src.iter().enumerate() {
            if x >= cut {
                self.cand_buf.push((x, i as u32));
            }
        }
        self.cand_buf.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        self.cand_buf.truncate(self.top_k.max(1));
        Some(max)
    }

    fn collect_cand_top(&mut self, top: &[(f32, u32)]) -> Option<f32> {
        let max = top[0].0;
        if !max.is_finite() {
            return None;
        }
        let cut = max - 18.0 * self.temperature;
        self.cand_buf.clear();
        self.cand_buf.extend(top.iter().copied().take_while(|&(x, _)| x >= cut).take(self.top_k.max(1)));
        Some(max)
    }

    /// Draws the token for output position `pos` from `logits`; `generated` is every token of the reply so far (the penalties
    /// look at its last `PENALTY_WINDOW`).  Deterministic in its arguments.
    pub fn sample(&mut self, logits: &[f32], pos: usize, generated: &[u32]) -> u32 {
        match self.collect_cand(logits, generated) {
            Some(max) => self.draw_buf(max, pos),
            None => argmax(logits),
        }
    }

    /// Whether a draw can be made from a row's 64 largest logits (`sample_top`) and give what `sample` gives from the whole row: no penalties (they move logits of tokens anywhere in the
    /// vocabulary), and a top-k of at most 64 (STATUS 159).
    pub fn top_ok(&self) -> bool {
        self.repeat_penalty == 1.0 && self.presence_penalty == 0.0 && self.frequency_penalty == 0.0 && self.top_k <= TOP_CANDIDATES
    }

    /// `sample` from the `TOP_CANDIDATES` largest logits of the row (largest first, ties to the lower id: the device's `topk_rows`); the same draw as `sample` on the whole row while `top_ok`.
    pub fn sample_top(&mut self, top: &[(f32, u32)], pos: usize) -> u32 {
        match self.collect_cand_top(top) {
            Some(max) => self.draw_buf(max, pos),
            None => top[0].1,
        }
    }

    fn filtered_raw_buf(&mut self, max: f32) -> (usize, f64) {
        let inv_t = 1.0 / self.temperature;
        self.prob_buf.clear();
        self.prob_buf.extend(self.cand_buf.iter().map(|&(x, _)| (((x - max) * inv_t) as f64).exp()));
        let total: f64 = self.prob_buf.iter().sum();
        for p in self.prob_buf.iter_mut() {
            *p /= total;
        }
        let floor = self.min_p as f64 * self.prob_buf[0];
        let mut keep = self.prob_buf.iter().take_while(|&&p| p >= floor).count().max(1);
        if self.top_p < 1.0 {
            let mut acc = 0.0;
            let mut n = 0;
            for &p in self.prob_buf.iter().take(keep) {
                acc += p;
                n += 1;
                if acc >= self.top_p as f64 {
                    break;
                }
            }
            keep = n.max(1);
        }
        let mass: f64 = self.prob_buf[..keep].iter().sum();
        (keep, mass)
    }

    fn fill_target_buf(&mut self, max: f32) {
        let (keep, mass) = self.filtered_raw_buf(max);
        self.target_buf.clear();
        self.target_buf.extend(
            self.cand_buf[..keep]
                .iter()
                .zip(self.prob_buf[..keep].iter())
                .map(|(&(_, id), &p)| (id, p / mass)),
        );
    }

    /// Normalized target probabilities after temperature, top-k, min-p, and top-p filtering from top-K logits.
    pub fn target_probs_top(&mut self, top: &[(f32, u32)]) -> Vec<(u32, f64)> {
        match self.collect_cand_top(top) {
            Some(max) => {
                self.fill_target_buf(max);
                self.target_buf.clone()
            }
            None => vec![(top[0].1, 1.0)],
        }
    }

    /// Normalized target probabilities after penalties, temperature, top-k, min-p, and top-p filtering from full logits.
    pub fn target_probs(&mut self, logits: &[f32], generated: &[u32]) -> Vec<(u32, f64)> {
        match self.collect_cand(logits, generated) {
            Some(max) => {
                self.fill_target_buf(max);
                self.target_buf.clone()
            }
            None => vec![(argmax(logits), 1.0)],
        }
    }

    fn verify_draft_slice(
        res_buf: &mut Vec<(u32, f64)>,
        seed: u64,
        target_p: &[(u32, f64)],
        draft_tok: u32,
        draft_cands: &[u32; 16],
        draft_q: &[f32; 16],
        pos: usize,
    ) -> Result<(), u32> {
        let p_d = target_p.iter().find(|&&(id, _)| id == draft_tok).map_or(0.0, |&(_, p)| p);
        let q_d: f64 = draft_cands
            .iter()
            .zip(draft_q.iter())
            .filter(|&(&c, _)| c == draft_tok)
            .map(|(_, &q)| q as f64)
            .sum();
        let u_acc = uniform_tagged(seed, pos, 0x000A_11CE_0001);
        if q_d > 0.0 && u_acc * q_d < p_d {
            return Ok(());
        }
        res_buf.clear();
        let mut res_mass = 0.0;
        for &(id, p) in target_p {
            let q_tok: f64 = draft_cands
                .iter()
                .zip(draft_q.iter())
                .filter(|&(&c, _)| c == id)
                .map(|(_, &q)| q as f64)
                .sum();
            let r = (p - q_tok).max(0.0);
            if r > 0.0 {
                res_buf.push((id, r));
                res_mass += r;
            }
        }
        let u_res = uniform_tagged(seed, pos, 0x0B0B_0002);
        if res_mass > 1e-15 {
            let mut u = u_res * res_mass;
            for &(id, r) in res_buf.iter() {
                if u < r {
                    return Err(id);
                }
                u -= r;
            }
            return Err(res_buf.last().unwrap().0);
        }
        let mut u = u_res;
        for &(id, p) in target_p {
            if u < p {
                return Err(id);
            }
            u -= p;
        }
        Err(target_p.last().unwrap().0)
    }

    /// Zero-allocation speculative rejection verification directly from top-K logits.
    pub fn verify_draft_top(
        &mut self,
        top: &[(f32, u32)],
        draft_tok: u32,
        draft_cands: &[u32; 16],
        draft_q: &[f32; 16],
        pos: usize,
    ) -> Result<(), u32> {
        if let Some(max) = self.collect_cand_top(top) {
            self.fill_target_buf(max);
        } else {
            self.target_buf.clear();
            self.target_buf.push((top[0].1, 1.0));
        }
        Self::verify_draft_slice(&mut self.res_buf, self.seed, &self.target_buf, draft_tok, draft_cands, draft_q, pos)
    }

    /// Zero-allocation speculative rejection verification directly from full vocabulary logits.
    pub fn verify_draft_full(
        &mut self,
        logits: &[f32],
        generated: &[u32],
        draft_tok: u32,
        draft_cands: &[u32; 16],
        draft_q: &[f32; 16],
        pos: usize,
    ) -> Result<(), u32> {
        if let Some(max) = self.collect_cand(logits, generated) {
            self.fill_target_buf(max);
        } else {
            self.target_buf.clear();
            self.target_buf.push((argmax(logits), 1.0));
        }
        Self::verify_draft_slice(&mut self.res_buf, self.seed, &self.target_buf, draft_tok, draft_cands, draft_q, pos)
    }

    /// Lossless speculative rejection verification + residual resampling (`Ok(())` accepts `draft_tok`, `Err(tok)` emits replacement).
    pub fn verify_draft(
        &mut self,
        target_p: &[(u32, f64)],
        draft_tok: u32,
        draft_cands: &[u32; 16],
        draft_q: &[f32; 16],
        pos: usize,
    ) -> Result<(), u32> {
        Self::verify_draft_slice(&mut self.res_buf, self.seed, target_p, draft_tok, draft_cands, draft_q, pos)
    }
}

/// Outcome of lossless 2-branch SpecInfer rejection verification at a root fork.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftPairOutcome {
    AcceptTrunk,
    AcceptBranch,
    Reject(u32),
}

impl Sampler {
    #[allow(clippy::too_many_arguments)]
    fn verify_draft_pair_slice(
        res_buf: &mut Vec<(u32, f64)>,
        seed: u64,
        target_p: &[(u32, f64)],
        trunk_tok: u32,
        branch_tok: u32,
        draft_cands: &[u32; 16],
        draft_q: &[f32; 16],
        pos: usize,
    ) -> DraftPairOutcome {
        let p_t = target_p.iter().find(|&&(id, _)| id == trunk_tok).map_or(0.0, |&(_, p)| p);
        let q_t: f64 = draft_cands
            .iter()
            .zip(draft_q.iter())
            .filter(|&(&c, _)| c == trunk_tok)
            .map(|(_, &q)| q as f64)
            .sum();
        let u_acc = uniform_tagged(seed, pos, 0x000A_11CE_0001);
        if q_t > 0.0 && u_acc * q_t < p_t {
            return DraftPairOutcome::AcceptTrunk;
        }
        res_buf.clear();
        let mut res_mass = 0.0;
        let mut r_b = 0.0;
        for &(id, p) in target_p {
            let q_tok: f64 = draft_cands
                .iter()
                .zip(draft_q.iter())
                .filter(|&(&c, _)| c == id)
                .map(|(_, &q)| q as f64)
                .sum();
            let r = (p - q_tok).max(0.0);
            if r > 0.0 {
                if id == branch_tok {
                    r_b = r;
                }
                res_buf.push((id, r));
                res_mass += r;
            }
        }
        if res_mass > 1e-15 {
            if branch_tok != trunk_tok && r_b > 0.0 {
                let u_b = uniform_tagged(seed, pos, 0x000A_11CE_0002);
                if u_b * res_mass < r_b {
                    return DraftPairOutcome::AcceptBranch;
                }
            }
            let rem_mass = if branch_tok != trunk_tok { res_mass - r_b } else { res_mass };
            if rem_mass > 1e-15 {
                let mut u = uniform_tagged(seed, pos, 0x0B0B_0002) * rem_mass;
                let mut last_id = None;
                for &(id, r) in res_buf.iter() {
                    if branch_tok != trunk_tok && id == branch_tok {
                        continue;
                    }
                    last_id = Some(id);
                    if u < r {
                        return DraftPairOutcome::Reject(id);
                    }
                    u -= r;
                }
                if let Some(id) = last_id {
                    return DraftPairOutcome::Reject(id);
                }
            }
            if branch_tok != trunk_tok && r_b > 0.0 {
                return DraftPairOutcome::AcceptBranch;
            }
        }
        let mut u = uniform_tagged(seed, pos, 0x0B0B_0002);
        for &(id, p) in target_p {
            if u < p {
                return DraftPairOutcome::Reject(id);
            }
            u -= p;
        }
        DraftPairOutcome::Reject(target_p.last().unwrap().0)
    }

    /// Lossless 2-branch SpecInfer verification directly from top-K logits.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_draft_pair_top(
        &mut self,
        top: &[(f32, u32)],
        trunk_tok: u32,
        branch_tok: u32,
        draft_cands: &[u32; 16],
        draft_q: &[f32; 16],
        pos: usize,
    ) -> DraftPairOutcome {
        if let Some(max) = self.collect_cand_top(top) {
            self.fill_target_buf(max);
        } else {
            self.target_buf.clear();
            self.target_buf.push((top[0].1, 1.0));
        }
        Self::verify_draft_pair_slice(
            &mut self.res_buf,
            self.seed,
            &self.target_buf,
            trunk_tok,
            branch_tok,
            draft_cands,
            draft_q,
            pos,
        )
    }

    /// Lossless 2-branch SpecInfer verification directly from full vocabulary logits.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_draft_pair_full(
        &mut self,
        logits: &[f32],
        generated: &[u32],
        trunk_tok: u32,
        branch_tok: u32,
        draft_cands: &[u32; 16],
        draft_q: &[f32; 16],
        pos: usize,
    ) -> DraftPairOutcome {
        if let Some(max) = self.collect_cand(logits, generated) {
            self.fill_target_buf(max);
        } else {
            self.target_buf.clear();
            self.target_buf.push((argmax(logits), 1.0));
        }
        Self::verify_draft_pair_slice(
            &mut self.res_buf,
            self.seed,
            &self.target_buf,
            trunk_tok,
            branch_tok,
            draft_cands,
            draft_q,
            pos,
        )
    }

    /// Lossless 2-branch SpecInfer verification from pre-normalized target probabilities.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_draft_pair(
        &mut self,
        target_p: &[(u32, f64)],
        trunk_tok: u32,
        branch_tok: u32,
        draft_cands: &[u32; 16],
        draft_q: &[f32; 16],
        pos: usize,
    ) -> DraftPairOutcome {
        Self::verify_draft_pair_slice(&mut self.res_buf, self.seed, target_p, trunk_tok, branch_tok, draft_cands, draft_q, pos)
    }

    /// The draw from `self.cand_buf` (largest first): the softmax at the temperature, min-p, top-p, then the uniform number of (seed, position).
    fn draw_buf(&mut self, max: f32, pos: usize) -> u32 {
        let (keep, mass) = self.filtered_raw_buf(max);
        let mut u = uniform(self.seed, pos) * mass;
        for k in 0..keep {
            if u < self.prob_buf[k] {
                return self.cand_buf[k].1;
            }
            u -= self.prob_buf[k];
        }
        self.cand_buf[keep - 1].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(n: usize) -> Vec<f32> {
        // a fixed pseudo-random landscape with a few clear leaders
        (0..n).map(|i| ((splitmix64(i as u64) >> 40) as f32 / 16777216.0) * 6.0 - 3.0).collect()
    }

    fn sampler(s: Sampling) -> Sampler {
        s.resolve(false, 7).expect("not greedy")
    }

    /// The device hands over each row's 64 largest logits (largest first, ties to the lower id); a draw from them is the draw from the whole row (STATUS 159).
    #[test]
    fn a_draw_from_the_top_64_is_the_draw_from_the_whole_row() {
        let top_of = |l: &[f32]| -> Vec<(f32, u32)> {
            let mut v: Vec<(f32, u32)> = l.iter().enumerate().map(|(i, &x)| (x, i as u32)).collect();
            v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            v.truncate(TOP_CANDIDATES);
            v
        };
        let configs = [
            Sampling { temperature: Some(0.7), top_k: Some(20), top_p: Some(0.95), seed: Some(3), ..Default::default() },
            Sampling { temperature: Some(1.0), top_k: Some(64), top_p: Some(1.0), seed: Some(4), ..Default::default() },
            Sampling { temperature: Some(1.5), top_k: Some(1), seed: Some(5), ..Default::default() },
            Sampling { temperature: Some(0.3), top_k: Some(40), min_p: Some(0.05), seed: Some(6), ..Default::default() },
            Sampling { temperature: Some(2.0), top_k: Some(30), top_p: Some(0.9), seed: Some(7), ..Default::default() },
        ];
        for (c, cfg) in configs.into_iter().enumerate() {
            let mut a = sampler(cfg.clone());
            let mut b = sampler(cfg);
            assert!(a.top_ok(), "config {c}");
            for pos in 0..300 {
                // a row with ties (values on a 0.25 grid) as well as a smooth one
                let l: Vec<f32> = (0..5000).map(|i| { let u = (splitmix64((pos * 5000 + i) as u64 ^ 0x77) >> 40) as f32 / 16777216.0; if pos % 2 == 0 { (u * 24.0).floor() * 0.25 } else { u * 8.0 } }).collect();
                assert_eq!(a.sample(&l, pos, &[]), b.sample_top(&top_of(&l), pos), "config {c} position {pos}");
            }
        }
        // top_k 0 (everything), a penalty: not for the top 64
        assert!(!sampler(Sampling { temperature: Some(1.0), top_k: Some(0), ..Default::default() }).top_ok());
        assert!(!sampler(Sampling { temperature: Some(1.0), top_k: Some(20), repeat_penalty: Some(1.1), ..Default::default() }).top_ok());
    }

    #[test]
    fn nothing_asked_is_greedy_and_temperature_zero_is_greedy() {
        assert!(Sampling::default().resolve(false, 1).is_none());
        assert!(Sampling { temperature: Some(0.0), ..Default::default() }.resolve(true, 1).is_none());
        assert!(Sampling { temperature: Some(0.0), top_p: Some(0.9), ..Default::default() }.resolve(false, 1).is_none());
        // the model default applies only when asked for
        assert!(Sampling::default().resolve(true, 1).is_some());
        // a request with only top_p set samples at the model's temperature
        let s = Sampling { top_p: Some(0.5), ..Default::default() }.resolve(false, 1).unwrap();
        assert_eq!(s.temperature, MODEL_TEMP);
    }

    #[test]
    fn same_seed_and_position_same_token_and_it_does_not_depend_on_the_call_order() {
        let l = logits(5000);
        let mut a = sampler(Sampling { temperature: Some(1.0), seed: Some(42), ..Default::default() });
        let mut b = a.clone();
        let fwd: Vec<u32> = (0..50).map(|p| a.sample(&l, p, &[])).collect();
        let mut back: Vec<u32> = (0..50).rev().map(|p| b.sample(&l, p, &[])).collect();
        back.reverse();
        assert_eq!(fwd, back, "a position's draw must not depend on the draws before it (speculation verifies out of order)");
        let mut c = sampler(Sampling { temperature: Some(1.0), seed: Some(43), ..Default::default() });
        let other: Vec<u32> = (0..50).map(|p| c.sample(&l, p, &[])).collect();
        assert_ne!(fwd, other, "another seed must give another stream");
    }

    #[test]
    fn low_temperature_approaches_argmax_and_top_k_one_is_argmax() {
        let l = logits(5000);
        let best = argmax(&l);
        let mut cold = sampler(Sampling { temperature: Some(0.00001), seed: Some(1), ..Default::default() });
        assert!((0..40).all(|p| cold.sample(&l, p, &[]) == best));
        let mut k1 = sampler(Sampling { temperature: Some(5.0), top_k: Some(1), seed: Some(1), ..Default::default() });
        assert!((0..40).all(|p| k1.sample(&l, p, &[]) == best));
    }

    #[test]
    fn top_k_and_top_p_and_min_p_bound_the_choices() {
        let l = logits(5000);
        let mut order: Vec<usize> = (0..l.len()).collect();
        order.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap());
        let top5: Vec<u32> = order[..5].iter().map(|&i| i as u32).collect();
        let mut s = sampler(Sampling { temperature: Some(3.0), top_k: Some(5), top_p: Some(1.0), seed: Some(9), ..Default::default() });
        let mut seen = std::collections::HashSet::new();
        for p in 0..400 {
            let t = s.sample(&l, p, &[]);
            assert!(top5.contains(&t), "top_k 5 drew outside the five best");
            seen.insert(t);
        }
        assert!(seen.len() >= 3, "a hot temperature over 5 candidates should spread");
        // min-p: logits 3.0, 2.9, 0.0 -> probabilities relative to the best 1, 0.905, 0.05
        let mut l3 = vec![-30.0f32; 20];
        l3[0] = 3.0;
        l3[1] = 2.9;
        l3[2] = 0.0;
        let mut m = sampler(Sampling { temperature: Some(1.0), min_p: Some(0.95), top_p: Some(1.0), top_k: Some(0), seed: Some(9), ..Default::default() });
        assert!((0..100).all(|p| m.sample(&l3, p, &[]) == 0));
        let mut m = sampler(Sampling { temperature: Some(1.0), min_p: Some(0.5), top_p: Some(1.0), top_k: Some(0), seed: Some(9), ..Default::default() });
        let drawn: std::collections::HashSet<u32> = (0..300).map(|p| m.sample(&l3, p, &[])).collect();
        assert_eq!(drawn, [0u32, 1].into_iter().collect());
        // top-p 0.5 of (0.51, 0.46, 0.03) is the best alone
        let mut tp = sampler(Sampling { temperature: Some(1.0), top_p: Some(0.5), top_k: Some(0), seed: Some(9), ..Default::default() });
        assert!((0..100).all(|p| tp.sample(&l3, p, &[]) == 0));
    }

    #[test]
    fn draws_follow_the_distribution() {
        // two tokens with logits ln(3) and 0: probabilities 0.75 / 0.25
        let mut l = vec![-30.0f32; 100];
        l[10] = (3.0f32).ln();
        l[20] = 0.0;
        let mut s = sampler(Sampling { temperature: Some(1.0), top_p: Some(1.0), top_k: Some(0), seed: Some(5), ..Default::default() });
        let n = 20000;
        let a = (0..n).filter(|&p| s.sample(&l, p, &[]) == 10).count() as f64 / n as f64;
        assert!((a - 0.75).abs() < 0.015, "got {a}");
    }

    #[test]
    fn penalties_push_repeated_tokens_down() {
        let mut l = vec![0.0f32; 50];
        l[3] = 5.0;
        l[4] = 4.9;
        let mut s = sampler(Sampling { temperature: Some(0.001), presence_penalty: Some(1.0), seed: Some(1), ..Default::default() });
        assert_eq!(s.sample(&l, 0, &[]), 3);
        assert_eq!(s.sample(&l, 1, &[3]), 4, "presence penalty must demote a token already generated");
        let mut r = sampler(Sampling { temperature: Some(0.001), repeat_penalty: Some(1.5), seed: Some(1), ..Default::default() });
        assert_eq!(r.sample(&l, 1, &[3]), 4);
        let mut f = sampler(Sampling { temperature: Some(0.001), frequency_penalty: Some(0.06), seed: Some(1), ..Default::default() });
        assert_eq!(f.sample(&l, 1, &[3]), 3, "one occurrence of a small frequency penalty is not enough");
        assert_eq!(f.sample(&l, 1, &[3, 3, 3]), 4);
    }

    #[test]
    fn speculative_rejection_sampling_is_lossless() {
        let mut sm = sampler(Sampling { temperature: Some(1.0), top_k: Some(64), top_p: Some(1.0), seed: Some(12345), ..Default::default() });
        let target_p = vec![(10u32, 0.50f64), (20, 0.30), (30, 0.15), (40, 0.05)];
        let mut draft_cands = [0u32; 16];
        let mut draft_q = [0.0f32; 16];
        draft_cands[0] = 10; draft_q[0] = 0.25;
        draft_cands[1] = 20; draft_q[1] = 0.50;
        draft_cands[2] = 30; draft_q[2] = 0.20;
        draft_cands[3] = 40; draft_q[3] = 0.05;

        let n = 100_000usize;
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        let mut accepted = 0usize;
        for pos in 0..n {
            // Draw draft token deterministically from draft_q using independent tag
            let u = uniform_tagged(999, pos, 0xD4AF7);
            let mut acc = 0.0f64;
            let mut d = draft_cands[3];
            for idx in 0..4 {
                acc += draft_q[idx] as f64;
                if u < acc {
                    d = draft_cands[idx];
                    break;
                }
            }
            let out = match sm.verify_draft(&target_p, d, &draft_cands, &draft_q, pos) {
                Ok(()) => {
                    accepted += 1;
                    d
                }
                Err(repl) => repl,
            };
            *counts.entry(out).or_insert(0) += 1;
        }
        // Theoretical expected acceptance = sum_x min(p(x), q(x)) = 0.25 + 0.30 + 0.15 + 0.05 = 0.75
        let acc_rate = accepted as f64 / n as f64;
        assert!((acc_rate - 0.75).abs() < 0.01, "expected accept ~0.75, got {acc_rate}");
        for &(id, p) in &target_p {
            let emp = *counts.get(&id).unwrap_or(&0) as f64 / n as f64;
            assert!((emp - p).abs() < 0.008, "token {id}: expected marginal {p}, got {emp}");
        }
        // Edge check: when penalised and non-finite, collect_cand handles cleanly
        let bad = vec![f32::NEG_INFINITY; 16];
        assert_eq!(sm.target_probs(&bad, &[]), vec![(0, 1.0)]);
    }

    #[test]
    fn verify_draft_pair_preserves_exact_target_distribution() {
        let mut sm = sampler(Sampling { temperature: Some(1.0), top_k: Some(64), top_p: Some(1.0), seed: Some(67890), ..Default::default() });
        let target_p = vec![(10u32, 0.45f64), (20, 0.35), (30, 0.12), (40, 0.08)];
        let mut draft_cands = [0u32; 16];
        let mut draft_q = [0.0f32; 16];
        draft_cands[0] = 20; draft_q[0] = 0.60;
        draft_cands[1] = 10; draft_q[1] = 0.25;
        draft_cands[2] = 30; draft_q[2] = 0.10;
        draft_cands[3] = 40; draft_q[3] = 0.05;

        let n = 100_000usize;
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        let mut trunk_hits = 0usize;
        let mut branch_hits = 0usize;
        for pos in 0..n {
            let u = uniform_tagged(4242, pos, 0xD4AF7);
            let mut acc = 0.0f64;
            let mut d = draft_cands[3];
            for idx in 0..4 {
                acc += draft_q[idx] as f64;
                if u < acc {
                    d = draft_cands[idx];
                    break;
                }
            }
            let b = if d == 10 { 20 } else { 10 };
            let tok = match sm.verify_draft_pair(&target_p, d, b, &draft_cands, &draft_q, pos) {
                DraftPairOutcome::AcceptTrunk => {
                    trunk_hits += 1;
                    d
                }
                DraftPairOutcome::AcceptBranch => {
                    branch_hits += 1;
                    b
                }
                DraftPairOutcome::Reject(rep) => rep,
            };
            *counts.entry(tok).or_insert(0) += 1;
        }
        assert!(trunk_hits > 0 && branch_hits > 0, "expected both trunk and branch accepts");
        for &(id, p) in &target_p {
            let emp = *counts.get(&id).unwrap_or(&0) as f64 / n as f64;
            assert!((emp - p).abs() < 0.005, "token {id}: expected marginal {p}, got {emp}");
        }
    }
}
