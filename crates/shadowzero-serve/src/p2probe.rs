//! P2's probe (docs/PLAN_PAIR_PIPELINING_2026-11-19.md): do two conversations on two threads overlap the two cards of a pair?  `SHADOWZERO_P2_PROBE=1 shadowzero serve MODEL --gpus A,B --slots 2`
//! loads the pair as `serve` does, then, instead of serving, decodes the same prompts first by one conversation, then by two at once (one thread each, one slot each), greedy, and
//! prints the aggregate speed of each and whether the replies are the same.  The decode loop is the engine's speculation round with the drafter on the second stage, cut into the
//! two sections a request needs from the stages: the first stage's (the previous round's rollback of that stage, its snapshot, the pass's first half) and the second's (its
//! snapshot, the pass's second half, the accept test, its rollback, the next draft).  Each stage has a lock; a prompt and a reset take both.  Not a server feature: it answers one question.

use shadowzero_cuda::session::{GpuSession, PairParts};
use shadowzero_model::chat::{render_for_arch, Message, Options, Role};
use shadowzero_model::tokenizer::Tokenizer;
use std::sync::Mutex;
use std::time::Instant;

struct Locks {
    a: Mutex<()>,
    b: Mutex<()>,
}

/// What a conversation's thread measured: seconds inside the first stage's sections, inside the second's, waiting for a stage lock, rounds, tokens.
#[derive(Default, Clone, Copy)]
struct Tally {
    in_a: f64,
    in_b: f64,
    wait: f64,
    prefill: f64,
    rounds: usize,
    tokens: usize,
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// One conversation's slot: its prompts one after the other (each a new conversation: reset, prompt, `gen_n` tokens), returning each prompt's generated tokens.
fn conversation(parts: &PairParts, locks: &Locks, slot: usize, prompts: &[(usize, Vec<u32>)], gen_n: usize) -> (Vec<(usize, Vec<u32>)>, Tally) {
    let mut out = Vec::new();
    let mut t = Tally::default();
    for (pi, prompt) in prompts {
        // the prompt, with both stages (the whole pair is one session here)
        let t_wait = Instant::now();
        let ga = locks.a.lock().unwrap();
        let gb = locks.b.lock().unwrap();
        t.wait += t_wait.elapsed().as_secs_f64();
        let t_pre = Instant::now();
        // SAFETY: both stage locks are held.
        let a = unsafe { parts.a() };
        let b = unsafe { parts.b() };
        a.section_begin();
        a.activate(slot);
        a.reset();
        let (head, last) = prompt.split_at(prompt.len() - 1);
        if !head.is_empty() {
            a.prefill_batch(head);
        }
        let logits = a.step(last[0]);
        let mut next = argmax(&logits);
        let mut snap_a = a.snapshot_local(false).unwrap();
        b.section_begin();
        let mut snap_b = b.snapshot_local(false).unwrap();
        let mut draft = b.dflash_draft(next, 3, 0.5);
        drop(gb);
        drop(ga);
        t.prefill += t_pre.elapsed().as_secs_f64();

        let mut generated: Vec<u32> = Vec::new();
        let mut pending_rb: Option<Vec<u32>> = None;
        while generated.len() < gen_n {
            let batch: Vec<u32> = std::iter::once(next).chain(draft.iter().copied()).collect();
            // the first stage's section
            let t_w = Instant::now();
            let g = locks.a.lock().unwrap();
            t.wait += t_w.elapsed().as_secs_f64();
            let t_s = Instant::now();
            let src = {
                // SAFETY: stage A's lock is held; only stage-local calls.
                let a = unsafe { parts.a() };
                a.section_begin();
                a.activate_slot(slot);
                if let Some(kept) = pending_rb.take() {
                    assert!(a.rollback_replay_local(&snap_a, &kept).unwrap(), "stage A could not replay its rollback");
                }
                a.snapshot_again_local(&mut snap_a).unwrap();
                a.stage_a_verify(&batch)
            };
            drop(g);
            t.in_a += t_s.elapsed().as_secs_f64();
            // the second stage's section
            let t_w = Instant::now();
            let g = locks.b.lock().unwrap();
            t.wait += t_w.elapsed().as_secs_f64();
            let t_s = Instant::now();
            {
                // SAFETY: stage B's lock is held; only stage-local calls.
                let b = unsafe { parts.b() };
                b.section_begin();
                b.activate_slot(slot);
                b.snapshot_again_local(&mut snap_b).unwrap();
                let top = b.top_available(batch.len());
                let (logits, tops) = b.stage_b_verify(src, &batch, top);
                let model_tok = |i: usize| if top { tops[i][0].1 } else { argmax(&logits[i]) };
                let mut keep = 1;
                for (i, &d) in draft.iter().enumerate() {
                    if model_tok(i) != d {
                        break;
                    }
                    keep += 1;
                }
                generated.extend_from_slice(&batch[..keep]);
                next = model_tok(keep - 1);
                if keep < batch.len() {
                    assert!(b.rollback_replay_local(&snap_b, &batch[..keep]).unwrap(), "stage B could not replay its rollback");
                    pending_rb = Some(batch[..keep].to_vec());
                }
                draft = if generated.len() < gen_n { b.dflash_draft(next, 3, 0.5) } else { Vec::new() };
            }
            drop(g);
            t.in_b += t_s.elapsed().as_secs_f64();
            t.rounds += 1;
        }
        generated.truncate(gen_n);
        t.tokens += generated.len();
        out.push((*pi, generated));
    }
    (out, t)
}

/// Runs the probe on a pair with at least two conversation slots.
pub fn run(sess: &mut GpuSession, tok: &Tokenizer, arch: &str) -> Result<(), String> {
    let slots = sess.slots();
    if slots < 2 {
        return Err("the probe needs `--slots 2`".into());
    }
    let parts = sess.parts()?;
    let path = std::env::var("SHADOWZERO_P2_PROMPTS").unwrap_or_else(|_| "bench/dfdata/varied36.json".into());
    let texts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))?;
    let k: usize = std::env::var("SHADOWZERO_P2_K").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let gen_n: usize = std::env::var("SHADOWZERO_P2_GEN").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let opts = Options { thinking: Some(false), ..Options::default() };
    let mut prompts: Vec<(usize, Vec<u32>)> = Vec::new();
    for (i, text) in texts.iter().take(2 * k).enumerate() {
        let rendered = render_for_arch(arch, &[Message::new(Role::User, text)], &opts)?;
        prompts.push((i, tok.encode(&rendered, true)));
    }
    if prompts.len() < 2 * k {
        return Err(format!("{path} has {} prompts, the probe wants {}", texts.len(), 2 * k));
    }
    let locks = Locks { a: Mutex::new(()), b: Mutex::new(()) };
    eprintln!("p2 probe: {k} prompts a conversation, {gen_n} tokens each, slots {slots}");
    // warm-up: both slots take one short prompt (the graphs of each slot are captured on first use)
    for slot in 0..2 {
        let _ = conversation(&parts, &locks, slot, &prompts[..1], 24);
    }
    let (c0, c1): (Vec<_>, Vec<_>) = (prompts[..k].to_vec(), prompts[k..2 * k].to_vec());
    let mut base: Option<Vec<Vec<u32>>> = None;
    // `SHADOWZERO_P2_ARMS=one|two`: only that arm (a profiler capture wants one kind of decode in it)
    let only = std::env::var("SHADOWZERO_P2_ARMS").unwrap_or_default();
    for (arm, two) in [("one conversation", false), ("two conversations", true), ("two conversations", true), ("one conversation", false)] {
        if (only == "one" && two) || (only == "two" && !two) {
            continue;
        }
        let t0 = Instant::now();
        let (outs, tallies): (Vec<(usize, Vec<u32>)>, Vec<Tally>) = if two {
            std::thread::scope(|sc| {
                let h0 = sc.spawn(|| conversation(&parts, &locks, 0, &c0, gen_n));
                let h1 = sc.spawn(|| conversation(&parts, &locks, 1, &c1, gen_n));
                let (o0, t0) = h0.join().unwrap();
                let (o1, t1) = h1.join().unwrap();
                (o0.into_iter().chain(o1).collect(), vec![t0, t1])
            })
        } else {
            let all: Vec<(usize, Vec<u32>)> = c0.iter().chain(c1.iter()).cloned().collect();
            let (o, t) = conversation(&parts, &locks, 0, &all, gen_n);
            (o, vec![t])
        };
        let wall = t0.elapsed().as_secs_f64();
        let tokens: usize = tallies.iter().map(|t| t.tokens).sum();
        let mut by_prompt: Vec<Vec<u32>> = vec![Vec::new(); 2 * k];
        for (i, g) in outs {
            by_prompt[i] = g;
        }
        let same = match &base {
            None => {
                base = Some(by_prompt.clone());
                "(the reference)".to_string()
            }
            Some(b) => format!("{} of {} prompts' replies equal the first run's", b.iter().zip(&by_prompt).filter(|(x, y)| x == y).count(), 2 * k),
        };
        let line: Vec<String> = tallies
            .iter()
            .map(|t| format!("[{} rounds, first stage {:.2} s, second stage {:.2} s, waiting {:.2} s, prompts {:.2} s]", t.rounds, t.in_a, t.in_b, t.wait, t.prefill))
            .collect();
        eprintln!("p2 probe: {arm}: {tokens} tokens in {wall:.2} s = {:.1} tok/s; {same}; {}", tokens as f64 / wall, line.join(" "));
    }
    Ok(())
}
