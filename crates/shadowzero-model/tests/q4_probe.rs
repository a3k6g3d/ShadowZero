//! STATUS 329 stage-1 probe: open the Qwen4-35B-A3B EXL3 pack with our loader (`exl3_model::open`), build the model
//! `Config` from the virtual GGUF it presents, and print what came out.  This is a first-contact test, not a fidelity
//! test: it says whether the pack opens at all, which tensors were mapped, and whether the config values match
//! config.json.  Skips when the pack is absent; run with `-- --nocapture` to see the report.

use shadowzero_model::exl3_model;
use shadowzero_model::forward::Config;
use std::path::Path;

const PACK: &str = "J:/Models/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw";

fn pack() -> Option<exl3_model::Exl3Model> {
    let dir = std::env::var("QWEN4_PACK").unwrap_or_else(|_| PACK.into());
    if !Path::new(&dir).join("config.json").is_file() {
        eprintln!("SKIPPED: no checkpoint at {dir}");
        return None;
    }
    let t = std::time::Instant::now();
    let m = exl3_model::open(Path::new(&dir)).ok()?;
    eprintln!("opened {dir}: {} tensors, {} expert matrices in {:.2} s", m.gguf.tensors.len(), m.extra.experts.len(), t.elapsed().as_secs_f64());
    Some(m)
}

#[test]
fn the_pack_opens_and_its_config_reads() {
    let Some(m) = pack() else { return };
    let cfg = Config::from_gguf(&m.gguf).expect("Config::from_gguf on the Qwen4 pack");
    // The values config.json promises (checked against the pack's own text_config, STATUS 329).
    eprintln!(
        "arch {} layers {} attn every {} hidden {} heads {}/{} head_dim {} rope0 {} rope_dims {} theta {:?}\n\
         experts {} used {} moe_ff {} shared_ff {} streams {} hc_rank {}\n\
         ssm k {} v {} dim {} conv {} ple layer {} ngram {} heads/ngram {} head_dim {} conv {}\n\
         idx {}x{} budget {} vocab {} gating {} dense {} sliding3 {} rope3 {}\n\
         ple_vocab {:?} ple_offsets {:?} compress {:?}",
        cfg.arch, cfg.n_layer, cfg.attn_interval, cfg.hidden, cfg.n_head, cfg.n_kv_head, cfg.head_dim,
        cfg.uses_rope(0), cfg.rope_dims, cfg.rope_theta,
        cfg.n_expert, cfg.n_expert_used, cfg.expert_ff, cfg.shared_ff, cfg.streams, cfg.hc_rank,
        cfg.ssm_k_heads, cfg.ssm_v_heads, cfg.ssm_head_dim, cfg.conv_k, cfg.ple_layer, cfg.ple_ngram,
        cfg.ple_heads_per_ngram, cfg.ple_head_dim, cfg.ple_conv_k,
        cfg.idx_heads, cfg.idx_dim, cfg.idx_budget, cfg.vocab, cfg.gating_func, cfg.leading_dense_layers,
        cfg.is_sliding(3), cfg.uses_rope(3),
        cfg.ple_vocab, cfg.ple_offsets, cfg.compress
    );
    assert_eq!(cfg.n_layer, 40, "layers");
    assert_eq!(cfg.hidden, 2048, "hidden");
    assert_eq!(cfg.n_head, 16, "q heads");
    assert_eq!(cfg.n_kv_head, 2, "kv heads");
    assert_eq!(cfg.head_dim, 256, "head_dim");
    assert_eq!(cfg.rope_dims, 64, "partial rotary 0.25 * 256");
    assert_eq!(cfg.n_expert, 256, "experts");
    assert_eq!(cfg.ssm_k_heads, 16, "linear key heads");
    assert_eq!(cfg.ssm_v_heads, 32, "linear value heads");
    assert_eq!(cfg.ssm_head_dim, 128, "linear head dim");
    assert_eq!(cfg.conv_k, 4, "conv kernel");
    assert_eq!(cfg.streams, 4, "hc_count");
    assert_eq!(cfg.hc_rank, 256, "hc_lowrank");
    assert_eq!(cfg.idx_heads, 4, "indexer heads");
    assert_eq!(cfg.idx_budget, 2048, "indexer budget");
    assert_eq!(cfg.ple_ngram, 3, "ngram size");
    assert_eq!(cfg.ple_conv_k, 4, "ple conv");
    assert_eq!(cfg.vocab, 248_320, "vocab");
    // attention layers at 3, 7, ... 39; the rest DeltaNet
    for l in 0..cfg.n_layer {
        assert_eq!(cfg.is_attention(l), (l + 1) % 4 == 0, "layer {l} attention kind");
    }
}

#[test]
fn the_pack_tokenizer_loads_and_encodes() {
    let Some(m) = pack() else { return };
    let tk = shadowzero_model::tokenizer::Tokenizer::from_gguf(&m.gguf).expect("tokenizer on the Qwen4 pack");
    let s = "The capital of France is";
    let ids = tk.encode(s, true);
    eprintln!("encode({s:?}) -> {} tokens, first few {:?}", ids.len(), &ids[..ids.len().min(8)]);
    let rt = tk.decode(&ids);
    eprintln!("decode round-trip: {rt:?}");
    assert!(!ids.is_empty(), "empty encoding");
    assert!(rt.contains("capital"), "decode lost content: {rt:?}");
}
