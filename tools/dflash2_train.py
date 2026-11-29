"""Fine-tune the DFlash 2 drafter (models/dflash2) on ShadowZero's own features.

Data: `feats.bin` files written by `shadowzero serve` with SHADOWZERO_DF_DUMP=dir (and optional `topk.bin` when
SHADOWZERO_DF_DUMP_TOPK=1 is set).  Tables: token_embd.f32 / output.f32 from
`shadowzero dump MODEL token_embd.weight|output.weight FILE` (the main model's own embedding and head).

Supports:
- Rank-R LoRA on every linear matrix + optional delta-anchored unfreezing of RMSNorms, short-conv base_kernels,
  and candidate_selector codebooks (`--unfreeze-extras`).
- Exponential slot-decay weighting (`--slot-decay`), top-K KL distillation (`--kl-weight`, `--kd-temp`),
  and teacher-forced + free-running selector loss (`--free-sel-weight`).
- Dual held-out evaluation: free-running greedy accepted length AND Focused (T=0.6) rejection-sampling
  expected accepted length when `topk.bin` teacher logits are available.
"""
import argparse
import glob
import math
import os
import shutil
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

H, NH, NKV, HD, LAYERS, BLOCK, RANK, TOPK, GROUP, EPS, THETA = 2560, 32, 8, 128, 5, 8, 256, 16, 16, 1e-6, 10000.0
NFEAT = 5 * H
IM_START, IM_END, THINK, END_THINK = 248045, 248046, 248068, 248069
ROLE_ASSISTANT = 74455

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="comma-separated training feature dirs")
ap.add_argument("--tables", default=None, help="dir with token_embd.f32 and output.f32 (default: --data[0])")
ap.add_argument("--model", default="models/dflash2")
ap.add_argument("--out", default="models/dflash2-ft")
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--anchors", type=int, default=16)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr", type=float, default=1.5e-4)
ap.add_argument("--codebook-lr", type=float, default=None, help="LR for unfrozen selector codebooks (default: 0.1 * --lr)")
ap.add_argument("--weight-decay", type=float, default=0.02, help="AdamW weight decay anchoring deltas toward base weights")
ap.add_argument("--rank", type=int, default=64)
ap.add_argument("--maxlen", type=int, default=2048)
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--eval-all", action="store_true", help="with --eval-only: every conversation, not the last tenth")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--device", default=None, help="CUDA device, e.g. cuda:1 (default: cuda:1 if >=2 GPUs else cuda:0)")
ap.add_argument("--max-seqs", type=int, default=0, help="max sequences to load from general/non-mixd18 dirs (or all dirs when single source)")
ap.add_argument("--val-data", default=None, help="optional comma-separated dirs for held-out validation")
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--domain-weight", type=float, default=0.5, help="fallback sampling weight for first dir when --source-weights omitted")
ap.add_argument("--source-weights", default=None, help="comma-separated sampling weights matching --data dirs")
ap.add_argument("--slot-decay", type=float, default=0.85, help="exponential per-slot loss weight decay across slots 0..6")
ap.add_argument("--kl-weight", type=float, default=0.7, help="weight for Top-K teacher KL distillation when topk.bin exists")
ap.add_argument("--kd-temp", type=float, default=0.6, help="temperature for Top-K KL distillation and Focused eval")
ap.add_argument("--free-sel-weight", type=float, default=0.5, help="weight for free-running selector CE alongside teacher-forced selector CE")
ap.add_argument("--unfreeze-extras", action="store_true", help="also train FP32 deltas for RMSNorms, conv base_kernels, and selector codebooks")
args = ap.parse_args()

if args.cpu or not torch.cuda.is_available():
    dev = "cpu"
elif args.device:
    dev = args.device
elif torch.cuda.device_count() >= 2:
    dev = "cuda:1"
else:
    dev = "cuda:0"
if dev.startswith("cuda"):
    torch.cuda.set_device(dev)
is_cuda = dev.startswith("cuda")
wdt = torch.float32 if dev == "cpu" else torch.bfloat16
torch.manual_seed(0)
np.random.seed(0)


# ------------------------------------------------------------------------------------------------------- data
def parse_topk_dir(d):
    """Parses `{d}/topk.bin` into a list of per-sequence `{pos: (ids[16], logits[16])}` dicts."""
    path = os.path.join(d, "topk.bin")
    if not os.path.exists(path):
        return None
    seqs = []
    cur = None
    with open(path, "rb", buffering=1 << 20) as fh:
        while True:
            hd = fh.read(8)
            if len(hd) < 8:
                break
            pos, k = struct.unpack("<II", hd)
            if pos == 0 and k == 0:
                if cur is not None:
                    seqs.append(cur)
                cur = {}
                continue
            ib = fh.read(4 * k)
            lb = fh.read(4 * k)
            if len(ib) < 4 * k or len(lb) < 4 * k:
                break
            if cur is None:
                cur = {}
            ids = np.frombuffer(ib, dtype="<u4").astype(np.int64)
            lgs = np.frombuffer(lb, dtype="<f4").astype(np.float16)
            if k < TOPK:
                pids = np.zeros(TOPK, dtype=np.int64)
                plgs = np.full(TOPK, -1e4, dtype=np.float16)
                pids[:k] = ids
                plgs[:k] = lgs
                ids, lgs = pids, plgs
            elif k > TOPK:
                ids, lgs = ids[:TOPK], lgs[:TOPK]
            cur[int(pos)] = (ids, lgs)
    if cur is not None:
        seqs.append(cur)
    return seqs


def generated_mask(tok):
    """True where the main model generated the token (an assistant turn after its template header)."""
    n = len(tok)
    m = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if tok[i] == IM_START and i + 2 < n and tok[i + 1] == ROLE_ASSISTANT:
            j = i + 3  # <|im_start|> assistant NEWLINE
            if j < n and tok[j] == THINK:
                k = j + 1
                while k < min(n, j + 4) and tok[k] != END_THINK:
                    k += 1
                if k < min(n, j + 4):
                    j = k + 2  # empty think block in header: answer follows
                else:
                    j = j + 2  # open think block: reasoning follows
            e = j
            while e < n and tok[e] != IM_END:
                e += 1
            m[j:min(e + 1, n)] = True
            i = e
        i += 1
    return m


def load_dir(d, max_seqs=0, max_store=None):
    """Loads one dir of `feats*.bin` (and optional `topk.bin`), keeping full captured tokens up to `max_store`."""
    tk_seqs = parse_topk_dir(d)
    raw_seqs = []
    done = False
    for path in sorted(glob.glob(f"{d}/feats*.bin")):
        if done:
            break
        cur = None
        with open(path, "rb", buffering=1 << 20) as fh:
            while True:
                head = fh.read(8)
                if len(head) < 8:
                    break
                p0, m = struct.unpack("<II", head)
                tb = fh.read(4 * m)
                fb = fh.read(4 * m * NFEAT)
                if len(tb) < 4 * m or len(fb) < 4 * m * NFEAT:
                    break
                if max_store and p0 >= max_store and (cur is None or p0 > len(cur["tok"])):
                    continue
                t = np.frombuffer(tb, dtype="<u4")
                if p0 == 0:
                    if cur is not None:
                        raw_seqs.append(cur)
                    if max_seqs and len(raw_seqs) >= max_seqs:
                        done = True
                        cur = None
                        break
                    cur = {"tok": [], "feat": []}
                if cur is None or p0 > len(cur["tok"]):
                    cur = None
                    continue
                keep = m if not max_store else max(0, min(m, max_store - p0))
                if keep == 0:
                    continue
                f = np.frombuffer(fb, dtype="<f4", count=m * NFEAT).reshape(m, NFEAT)[:keep].astype(np.float16)
                del cur["tok"][p0:]
                del cur["feat"][p0:]
                cur["tok"].extend(t[:keep].tolist())
                cur["feat"].extend(f)
        if cur is not None and not done:
            raw_seqs.append(cur)

    out = []
    for idx, s in enumerate(raw_seqs):
        if len(s["tok"]) >= 48:
            tok = np.array(s["tok"], dtype=np.int64)
            gen = generated_mask(tok)
            if not np.any(gen[8:-BLOCK]):
                s["feat"] = None
                continue
            tk = tk_seqs[idx] if (tk_seqs is not None and idx < len(tk_seqs)) else None
            out.append((tok, np.stack(s["feat"]), gen, tk))
        s["feat"] = None
    return out


def verify_topk_alignment(name, seqs):
    """Checks that tok[pos] appears inside topk_ids[pos] to catch any off-by-one before training."""
    checked, in_topk, top1 = 0, 0, 0
    for tok, _, gen, tk in seqs:
        if not tk:
            continue
        for pos, (ids, _) in tk.items():
            if 0 <= pos < len(tok) and gen[pos]:
                checked += 1
                t = int(tok[pos])
                if t == int(ids[0]):
                    top1 += 1
                if t in ids:
                    in_topk += 1
    if checked > 0:
        hit_pct = 100.0 * in_topk / checked
        top1_pct = 100.0 * top1 / checked
        print(f"  topk align [{name}]: checked={checked:,} in_top16={hit_pct:.2f}% top1={top1_pct:.2f}%", flush=True)
        if hit_pct < 50.0:
            raise RuntimeError(f"topk alignment check failed for {name}: only {hit_pct:.2f}% in top-16")


def anchors_of(gen, start, L, k, np_rng=None):
    """k anchor positions (start+8 <= a < start+L-BLOCK) inside generated spans."""
    ok = np.where(gen[start:start + L])[0]
    ok = ok[(ok >= 8) & (ok < L - BLOCK)]
    if len(ok) == 0:
        return None
    if np_rng is None:
        return torch.from_numpy(ok[np.random.randint(len(ok), size=k)])
    return torch.from_numpy(ok[np_rng.randint(len(ok), size=k)])


def pick_window(tok_np, gen_np, maxlen, random_slice=False):
    n = len(tok_np)
    if n <= maxlen or not random_slice:
        return 0, min(n, maxlen)
    valid_a = np.where(gen_np)[0]
    valid_a = valid_a[(valid_a >= 8) & (valid_a < n - BLOCK)]
    if len(valid_a) == 0:
        return 0, maxlen
    target = int(valid_a[np.random.randint(len(valid_a))])
    lo_min = max(0, target - maxlen + BLOCK + 1)
    lo_max = min(max(0, target - 8), n - maxlen)
    if lo_min > lo_max:
        s0 = max(0, min(n - maxlen, target - maxlen // 2))
    else:
        s0 = int(np.random.randint(lo_min, lo_max + 1))
    return s0, maxlen


# ---------------------------------------------------------------------------------------------------- model
def rms(x, w):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.float()


def rope(x, pos):
    half = HD // 2
    inv = THETA ** (-torch.arange(half, dtype=torch.float32, device=x.device) / half)
    ang = pos[..., None].float() * inv
    c, s = ang.cos()[..., None, :], ang.sin()[..., None, :]
    a, b = x[..., :half].float(), x[..., half:].float()
    return torch.cat([a * c - b * s, b * c + a * s], -1)


class Drafter:
    def __init__(self, path, rank, unfreeze_extras=False):
        self.W = {}
        with safe_open(path, "pt") as f:
            for k in f.keys():
                self.W[k] = f.get_tensor(k).to(dev, wdt)
        self.lora = {}
        self.deltas = {}
        self.scale = 2.0
        lin_names = ["fc.weight", "candidate_selector.hidden_projection.weight"]
        extra_names = ["hidden_norm.weight", "norm.weight"]
        cb_names = ["candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"]
        for i in range(LAYERS):
            p = f"layers.{i}"
            lin_names += [f"{p}.self_attn.{x}_proj.weight" for x in "qkvo"]
            lin_names += [f"{p}.mlp.{x}_proj.weight" for x in ("gate", "up", "down")]
            lin_names += [f"{p}.attention_conv.kernel_projection.weight", f"{p}.mlp_conv.kernel_projection.weight"]
            extra_names += [
                f"{p}.input_layernorm.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.self_attn.q_norm.weight",
                f"{p}.self_attn.k_norm.weight",
                f"{p}.attention_conv.base_kernel",
                f"{p}.mlp_conv.base_kernel",
            ]
        for n in lin_names:
            out_f, in_f = self.W[n].shape
            A = torch.empty(rank, in_f, device=dev)
            torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            B = torch.zeros(out_f, rank, device=dev)
            self.lora[n] = (A.requires_grad_(), B.requires_grad_())
        if unfreeze_extras:
            for n in extra_names + cb_names:
                self.deltas[n] = torch.zeros_like(self.W[n], dtype=torch.float32, device=dev).requires_grad_()

    def param_groups(self, lr, codebook_lr, weight_decay):
        groups = [
            {"params": [t for ab in self.lora.values() for t in ab], "lr": lr, "weight_decay": weight_decay},
        ]
        norm_conv = [p for n, p in self.deltas.items() if "codebook" not in n]
        cbs = [p for n, p in self.deltas.items() if "codebook" in n]
        if norm_conv:
            groups.append({"params": norm_conv, "lr": lr * 0.5, "weight_decay": weight_decay})
        if cbs:
            groups.append({"params": cbs, "lr": codebook_lr, "weight_decay": weight_decay})
        return groups

    def all_params(self):
        return [t for ab in self.lora.values() for t in ab] + list(self.deltas.values())

    def w(self, name):
        base = self.W[name]
        return base.float() + self.deltas[name] if name in self.deltas else base

    def lin(self, x, name):
        y = F.linear(x, self.W[name])
        if name in self.lora:
            A, B = self.lora[name]
            y = y + F.linear(F.linear(x, A.to(x.dtype)), B.to(x.dtype)) * self.scale
        return y

    def conv(self, x, delta, base, side):
        G = H // GROUP
        d = delta[..., side, :, :].unsqueeze(-1)
        b = base.float().reshape(2, 2, G, GROUP)[side]
        coef = b + d
        xb = x.float().reshape(*x.shape[:-1], G, GROUP)
        prev = torch.cat([torch.zeros_like(xb[..., :1, :, :]), xb[..., :-1, :, :]], -3)
        out = coef[..., 0, :, :] * xb + coef[..., 1, :, :] * prev
        return out.reshape(*x.shape)

    def ctx_kv(self, feats):
        L = feats.shape[0]
        ch = rms(self.lin(feats, "fc.weight"), self.w("hidden_norm.weight"))
        pos = torch.arange(L, device=feats.device)
        out = []
        for i in range(LAYERS):
            p = f"layers.{i}.self_attn"
            k = self.lin(ch.to(wdt), f"{p}.k_proj.weight").reshape(L, NKV, HD)
            k = rope(rms(k, self.w(f"{p}.k_norm.weight")), pos)
            v = self.lin(ch.to(wdt), f"{p}.v_proj.weight").reshape(L, NKV, HD)
            out.append((k.to(wdt), v.to(wdt)))
        return out

    def block(self, emb, anchors, kv):
        N = emb.shape[0]
        L = kv[0][0].shape[0]
        bpos = anchors[:, None] + torch.arange(BLOCK, device=emb.device)[None]
        kpos = torch.arange(L, device=emb.device)
        mask = torch.cat([kpos[None, :] < anchors[:, None], torch.ones(N, BLOCK, dtype=torch.bool, device=emb.device)], 1)
        mask = mask[:, None, None, :]
        res = None
        x = emb
        G = H // GROUP
        for i in range(LAYERS):
            pre, p = f"layers.{i}", f"layers.{i}.self_attn"
            res = x.float() if res is None else x.float() + res
            xn = rms(res, self.w(f"{pre}.input_layernorm.weight"))
            kp = self.lin(xn.to(wdt), f"{pre}.attention_conv.kernel_projection.weight").float().reshape(N, BLOCK, 2, 2, G)
            xc = self.conv(xn, kp, self.w(f"{pre}.attention_conv.base_kernel"), 0).to(wdt)
            q = self.lin(xc, f"{p}.q_proj.weight").reshape(N, BLOCK, NH, HD)
            k = self.lin(xc, f"{p}.k_proj.weight").reshape(N, BLOCK, NKV, HD)
            v = self.lin(xc, f"{p}.v_proj.weight").reshape(N, BLOCK, NKV, HD)
            q = rope(rms(q, self.w(f"{p}.q_norm.weight")), bpos).to(wdt)
            k = rope(rms(k, self.w(f"{p}.k_norm.weight")), bpos).to(wdt)
            K = torch.cat([kv[i][0][None].expand(N, -1, -1, -1), k], 1)
            V = torch.cat([kv[i][1][None].expand(N, -1, -1, -1), v], 1)
            K = K.repeat_interleave(NH // NKV, 2).permute(0, 2, 1, 3)
            V = V.repeat_interleave(NH // NKV, 2).permute(0, 2, 1, 3)
            ao = F.scaled_dot_product_attention(q.permute(0, 2, 1, 3), K, V, attn_mask=mask)
            ao = ao.permute(0, 2, 1, 3).reshape(N, BLOCK, NH * HD)
            o = self.lin(ao.to(wdt), f"{p}.o_proj.weight")
            o = self.conv(o, kp, self.w(f"{pre}.attention_conv.base_kernel"), 1)
            res = o + res
            xn2 = rms(res, self.w(f"{pre}.post_attention_layernorm.weight"))
            mp = self.lin(xn2.to(wdt), f"{pre}.mlp_conv.kernel_projection.weight").float().reshape(N, BLOCK, 2, 2, G)
            xm = self.conv(xn2, mp, self.w(f"{pre}.mlp_conv.base_kernel"), 0).to(wdt)
            g = self.lin(xm, f"{pre}.mlp.gate_proj.weight")
            u = self.lin(xm, f"{pre}.mlp.up_proj.weight")
            mo = self.lin(F.silu(g) * u, f"{pre}.mlp.down_proj.weight")
            x = self.conv(mo, mp, self.w(f"{pre}.mlp_conv.base_kernel"), 1)
        res = x.float() + res
        return rms(res, self.w("norm.weight"))

    def codebook(self, name, idx):
        out = self.W[name][idx].float()
        if name in self.deltas:
            out = out + self.deltas[name][idx]
        return out


def load_table(path, rows=248320):
    out = torch.empty(rows, H, dtype=wdt, device=dev)
    mm = np.memmap(path, dtype="<f4", mode="r", shape=(rows, H))
    for s in range(0, rows, 16384):
        out[s:s + 16384] = torch.from_numpy(np.array(mm[s:s + 16384], copy=True)).to(dev, wdt)
    return out


def sample_block(emb_table, tok, anchors):
    N = anchors.shape[0]
    ids = torch.full((N, BLOCK), 248077, dtype=torch.long, device=dev)
    ids[:, 0] = tok[anchors]
    return emb_table[ids]


def selector_scores(model, hid, cand, unary, prev):
    hp = model.lin(hid.to(wdt), "candidate_selector.hidden_projection.weight").float()
    P = model.codebook("candidate_selector.predecessor_codebook", prev)
    S = model.codebook("candidate_selector.successor_codebook", cand)
    return unary + torch.einsum("ner,necr->nec", P * hp, S)


def slot_weights_vec(decay, device):
    w = torch.tensor([decay ** e for e in range(BLOCK - 1)], dtype=torch.float32, device=device)
    return w / w.mean()


def forward_loss(model, emb_table, head, tok, feats, anchors, tk_map=None, pos_offset=0, slot_w=None):
    kv = model.ctx_kv(feats)
    emb = sample_block(emb_table, tok, anchors)
    hid = model.block(emb, anchors, kv)[:, 1:]  # [N, 7, H]
    N = anchors.shape[0]
    S7 = BLOCK - 1
    offsets = torch.arange(1, BLOCK, device=dev)[None]  # [1, 7]
    tgt = tok[anchors[:, None] + offsets]  # [N, 7]
    prev_tf = tok[anchors[:, None] + torch.arange(0, S7, device=dev)[None]]  # [N, 7]
    logits = F.linear(hid.to(wdt), head).float()  # [N, 7, V]

    sw = slot_w[None, :].expand(N, S7) if slot_w is not None else torch.ones((N, S7), device=dev)
    ce_map = F.cross_entropy(logits.reshape(N * S7, -1), tgt.reshape(-1), reduction="none").reshape(N, S7)
    ce = (ce_map * sw).mean()

    kl = ce * 0.0
    if tk_map and args.kl_weight > 0.0:
        orig_pos = (anchors[:, None] + offsets + pos_offset).cpu().numpy()
        rows_n, rows_e, kd_ids, kd_lgs, kd_w = [], [], [], [], []
        sw_cpu = sw.detach().cpu().numpy()
        for ni in range(N):
            for ei in range(S7):
                rec = tk_map.get(int(orig_pos[ni, ei]))
                if rec is not None:
                    rows_n.append(ni)
                    rows_e.append(ei)
                    kd_ids.append(rec[0])
                    kd_lgs.append(rec[1])
                    kd_w.append(sw_cpu[ni, ei])
        if rows_n:
            rn = torch.tensor(rows_n, dtype=torch.long, device=dev)
            re = torch.tensor(rows_e, dtype=torch.long, device=dev)
            t_ids = torch.from_numpy(np.stack(kd_ids)).to(dev, torch.long)
            t_lgs = torch.from_numpy(np.stack(kd_lgs).astype(np.float32)).to(dev)
            kw = torch.tensor(kd_w, dtype=torch.float32, device=dev)
            T = args.kd_temp
            s_row = logits[rn, re] / T
            p_t = F.softmax(t_lgs / T, dim=-1)
            log_p_t = F.log_softmax(t_lgs / T, dim=-1)
            log_z = torch.logsumexp(s_row, dim=-1, keepdim=True)
            log_p_s = s_row.gather(-1, t_ids) - log_z
            kl_row = (p_t * (log_p_t - log_p_s)).sum(-1) * (T * T)
            kl = (kl_row * kw).sum() / kw.sum().clamp_min(1e-6)

    vals, cand = logits.topk(TOPK, -1)
    # Teacher-forced selector loss
    scores_tf = selector_scores(model, hid, cand, vals, prev_tf)
    hit_tf = cand == tgt[..., None]
    has_tf = hit_tf.any(-1)
    if has_tf.any():
        idx_tf = hit_tf.float().argmax(-1)
        ls_tf = F.cross_entropy(scores_tf[has_tf], idx_tf[has_tf], reduction="none")
        sel_tf = (ls_tf * sw[has_tf]).sum() / sw[has_tf].sum().clamp_min(1e-6)
    else:
        sel_tf = ce * 0.0

    # Free-running selector loss (aligns live df_walk transitions)
    sel_fr = ce * 0.0
    if args.free_sel_weight > 0.0:
        with torch.no_grad():
            hp_det = model.lin(hid.detach().to(wdt), "candidate_selector.hidden_projection.weight").float()
            prev_list = []
            cur_p = tok[anchors]
            for e in range(S7):
                prev_list.append(cur_p)
                P_e = model.codebook("candidate_selector.predecessor_codebook", cur_p)
                S_e = model.codebook("candidate_selector.successor_codebook", cand[:, e])
                sc_e = vals[:, e] + torch.einsum("nr,ncr->nc", P_e * hp_det[:, e], S_e)
                cur_p = cand[:, e].gather(1, sc_e.argmax(-1, keepdim=True))[:, 0]
            prev_free = torch.stack(prev_list, dim=1)
        scores_fr = selector_scores(model, hid, cand, vals, prev_free)
        if has_tf.any():
            idx_tf = hit_tf.float().argmax(-1)
            ls_fr = F.cross_entropy(scores_fr[has_tf], idx_tf[has_tf], reduction="none")
            sel_fr = (ls_fr * sw[has_tf]).sum() / sw[has_tf].sum().clamp_min(1e-6)

    return ce, kl, sel_tf + args.free_sel_weight * sel_fr


@torch.no_grad()
def evaluate(model, emb_table, head, data, n_per_seq=24, seqs=None):
    """Computes free-running Greedy accepted prefix (of 7) and analytical Focused (T=0.6) rejection-sampling expected length."""
    model_acc, slot_hit, slot_n, total = 0.0, np.zeros(7), np.zeros(7), 0
    foc_acc, foc_n = 0.0, 0
    np_rng = np.random.RandomState(1)
    th_gen = torch.Generator(device=dev).manual_seed(1)
    T = args.kd_temp
    for tok_np, feat_np, gen_np, tk_map in (data[:seqs] if seqs else data):
        L = min(len(tok_np), args.maxlen)
        if L < 40:
            continue
        anchors = anchors_of(gen_np, 0, L, n_per_seq, np_rng=np_rng)
        if anchors is None:
            continue
        tok = torch.from_numpy(tok_np[:L]).to(dev)
        feats = torch.from_numpy(feat_np[:L].astype(np.float32)).to(dev).to(wdt)
        anchors = anchors.to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=is_cuda):
            kv = model.ctx_kv(feats)
            emb = sample_block(emb_table, tok, anchors)
            hid = model.block(emb, anchors, kv)[:, 1:]
            logits = F.linear(hid.to(wdt), head).float()
            vals, cand = logits.topk(TOPK, -1)
        N = anchors.shape[0]
        tgt = tok[anchors[:, None] + torch.arange(1, BLOCK, device=dev)[None]]
        hp = model.lin(hid.to(wdt), "candidate_selector.hidden_projection.weight").float()

        # Greedy free-running walk
        prev = tok[anchors]
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        acc = torch.zeros(N, device=dev)
        for e in range(7):
            P_e = model.codebook("candidate_selector.predecessor_codebook", prev)
            S_e = model.codebook("candidate_selector.successor_codebook", cand[:, e])
            sc = vals[:, e] + torch.einsum("nr,ncr->nc", P_e * hp[:, e], S_e)
            pick = cand[:, e].gather(1, sc.argmax(-1, keepdim=True))[:, 0]
            ok = pick == tgt[:, e]
            alive = alive & ok
            acc += alive.float()
            prev = pick
            slot_hit[e] += ok.sum().item()
            slot_n[e] += N
        model_acc += acc.sum().item()
        total += N

        # Analytical Focused (T=0.6) rejection-sampling acceptance where teacher topk exists for slot 0..6
        if tk_map:
            a_cpu = anchors.cpu().numpy()
            full_rows = [ni for ni, a in enumerate(a_cpu) if all((int(a) + 1 + e) in tk_map for e in range(7))]
            if full_rows:
                idx_r = torch.tensor(full_rows, dtype=torch.long, device=dev)
                prev_f = tok[anchors[idx_r]]
                surv = torch.ones(len(full_rows), dtype=torch.float32, device=dev)
                f_acc = torch.zeros(len(full_rows), dtype=torch.float32, device=dev)
                for e in range(7):
                    t_ids = torch.from_numpy(np.stack([tk_map[int(a_cpu[ni]) + 1 + e][0] for ni in full_rows])).to(dev, torch.long)
                    t_lgs = torch.from_numpy(np.stack([tk_map[int(a_cpu[ni]) + 1 + e][1] for ni in full_rows]).astype(np.float32)).to(dev)
                    P_f = model.codebook("candidate_selector.predecessor_codebook", prev_f)
                    c_e = cand[idx_r, e]
                    S_f = model.codebook("candidate_selector.successor_codebook", c_e)
                    sc_f = vals[idx_r, e] + torch.einsum("nr,ncr->nc", P_f * hp[idx_r, e], S_f)
                    q_draft = F.softmax(sc_f / T, dim=-1)
                    p_tgt = F.softmax(t_lgs / T, dim=-1)
                    match = (c_e[:, :, None] == t_ids[:, None, :]).float()
                    p_on_c = (match * p_tgt[:, None, :]).sum(-1)
                    p_acc = torch.minimum(q_draft, p_on_c).sum(-1)
                    surv = surv * p_acc
                    f_acc += surv
                    draw = torch.multinomial(q_draft, 1, generator=th_gen)[:, 0]
                    prev_f = c_e.gather(1, draw[:, None])[:, 0]
                foc_acc += f_acc.sum().item()
                foc_n += len(full_rows)

    greedy_mean = model_acc / max(1, total)
    focused_mean = (foc_acc / foc_n) if foc_n > 0 else None
    return greedy_mean, slot_hit / np.maximum(1, slot_n), focused_mean


def snapshot_state(model):
    return (
        {k: (A.detach().cpu().clone(), B.detach().cpu().clone()) for k, (A, B) in model.lora.items()},
        {k: d.detach().cpu().clone() for k, d in model.deltas.items()},
    )


def restore_state(model, state):
    loras, deltas = state
    for k, (a, b) in loras.items():
        A, B = model.lora[k]
        A.data.copy_(a.to(dev))
        B.data.copy_(b.to(dev))
    for k, d in deltas.items():
        model.deltas[k].data.copy_(d.to(dev))


def merge(model, path_in, path_out):
    out = {}
    with safe_open(path_in, "pt") as f:
        for k in f.keys():
            w = f.get_tensor(k)
            if k in model.lora:
                A, B = model.lora[k]
                w = (w.float() + (B @ A).detach().cpu().float() * model.scale).to(torch.bfloat16)
            elif k in model.deltas:
                w = (w.float() + model.deltas[k].detach().cpu().float()).to(torch.bfloat16)
            out[k] = w.contiguous()
    save_file(out, path_out, metadata={"format": "pt"})


def main():
    t0 = time.time()
    print(f"device={dev}, rank={args.rank}, maxlen={args.maxlen}, unfreeze_extras={args.unfreeze_extras}, kl={args.kl_weight}@{args.kd_temp}, slot_decay={args.slot_decay}", flush=True)
    data_dirs = [d.strip() for d in args.data.split(",") if d.strip()]
    pools = []
    for idx, d in enumerate(data_dirs):
        is_mixd18 = os.path.basename(d.rstrip("/\\")).startswith("mixd18")
        cap = args.max_seqs if (args.max_seqs and (len(data_dirs) == 1 or not is_mixd18)) else 0
        # Keep larger raw lengths on mixd18 dirs so random windows cover >2048 conversations; cap non-mixd18 at maxlen
        max_store = None if is_mixd18 else args.maxlen
        seqs = load_dir(d, max_seqs=cap, max_store=max_store)
        pools.append(seqs)
        verify_topk_alignment(d, seqs)
        print(f"  train pool [{d}]: {len(seqs)} seqs, {sum(len(s[0]) for s in seqs):,} tok", flush=True)

    if args.source_weights:
        sw = [float(x) for x in args.source_weights.split(",")]
        assert len(sw) == len(pools), "--source-weights length must match --data dirs"
        s_tot = sum(sw)
        weights = [w / s_tot for w in sw]
    elif len(pools) > 1 and 0.0 < args.domain_weight < 1.0:
        rest = (1.0 - args.domain_weight) / (len(pools) - 1)
        weights = [args.domain_weight] + [rest] * (len(pools) - 1)
    else:
        weights = [1.0 / len(pools)] * len(pools)

    if args.val_data:
        val_dirs = [d.strip() for d in args.val_data.split(",") if d.strip()]
        val = []
        for vd in val_dirs:
            vs = load_dir(vd, max_seqs=0, max_store=args.maxlen)
            verify_topk_alignment(vd, vs)
            print(f"  val pool [{vd}]: {len(vs)} seqs, {sum(len(s[0]) for s in vs):,} tok", flush=True)
            val.extend(vs)
        train_pools = pools
    else:
        all_s = [s for p in pools for s in p]
        nval = max(4, len(all_s) // 10)
        val = all_s if args.eval_all else all_s[-nval:]
        train_pools = [all_s[:-nval]]
        weights = [1.0]

    print(f"Loaded in {time.time() - t0:.0f} s | sampling weights={np.round(weights, 3)}", flush=True)
    tdir = args.tables or data_dirs[0]
    emb_table = load_table(f"{tdir}/token_embd.f32")
    head = load_table(f"{tdir}/output.f32")
    model = Drafter(f"{args.model}/model.safetensors", args.rank, unfreeze_extras=args.unfreeze_extras)
    for p in model.all_params():
        p.requires_grad_(not args.eval_only)

    base = evaluate(model, emb_table, head, val)
    foc_str = f", focused@T={args.kd_temp} {base[2]:.3f}" if base[2] is not None else ""
    print(f"baseline: greedy {base[0]:.3f} of 7; slot hits {np.round(base[1], 3)}{foc_str}", flush=True)
    if args.eval_only:
        return

    cb_lr = args.codebook_lr if args.codebook_lr is not None else args.lr * 0.1
    opt = torch.optim.AdamW(model.param_groups(args.lr, cb_lr, args.weight_decay), betas=(0.9, 0.99))
    sched = lambda s: min(1.0, (s + 1) / 50) * (0.5 * (1 + math.cos(math.pi * s / args.steps)) * 0.95 + 0.05)
    slot_w = slot_weights_vec(args.slot_decay, dev)

    def composite_score(r):
        g_ratio = r[0] / max(1e-6, base[0])
        if base[2] is not None and r[2] is not None:
            f_ratio = r[2] / max(1e-6, base[2])
            # Protect greedy while rewarding Focused T=0.6 gains
            if g_ratio < 0.995:
                return -1.0 + g_ratio
            return 0.5 * g_ratio + 0.5 * f_ratio
        return g_ratio

    best = (1.0, None, base)
    pool_cdf = np.cumsum(weights)
    for step in range(args.steps):
        for g_ in opt.param_groups:
            base_lr = g_["lr"] if step == 0 else g_.setdefault("base_lr", g_["lr"])
            g_.setdefault("base_lr", base_lr)
            g_["lr"] = g_["base_lr"] * sched(step)
        lc = lk = ls = 0.0
        for _ in range(args.accum):
            pi = int(np.searchsorted(pool_cdf, np.random.random(), side="right"))
            pi = min(pi, len(train_pools) - 1)
            pool = train_pools[pi]
            if not pool:
                continue
            tok_np, feat_np, gen_np, tk_map = pool[np.random.randint(len(pool))]
            s0, L = pick_window(tok_np, gen_np, args.maxlen, random_slice=True)
            tok = torch.from_numpy(tok_np[s0:s0 + L]).to(dev)
            feats = torch.from_numpy(feat_np[s0:s0 + L].astype(np.float32)).to(dev).to(wdt)
            anchors = anchors_of(gen_np, s0, L, args.anchors)
            if anchors is None:
                continue
            anchors = anchors.to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=is_cuda):
                ce, kl, sel = forward_loss(model, emb_table, head, tok, feats, anchors, tk_map=tk_map, pos_offset=s0, slot_w=slot_w)
            loss = (0.5 * ce + args.kl_weight * kl + sel).div(args.accum)
            loss.backward()
            lc += ce.item() / args.accum
            lk += kl.item() / args.accum
            ls += sel.item() / args.accum
        torch.nn.utils.clip_grad_norm_(model.all_params(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 25 == 0:
            print(f"step {step}: ce {lc:.3f} kl {lk:.3f} sel {ls:.3f} ({time.time() - t0:.0f} s)", flush=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            r = evaluate(model, emb_table, head, val)
            sc = composite_score(r)
            tag = ""
            if sc > best[0]:
                best = (sc, snapshot_state(model), r)
                tag = " [new best]"
            f_s = f", focused {r[2]:.3f} (base {base[2]:.3f})" if r[2] is not None else ""
            print(
                f"  eval at {step + 1}: greedy {r[0]:.3f} (base {base[0]:.3f}){f_s}; slot {np.round(r[1], 3)}{tag}",
                flush=True,
            )
    if best[1] is not None:
        r = best[2]
        f_s = f", focused {r[2]:.3f}" if r[2] is not None else ""
        print(f"restoring best checkpoint (score {best[0]:.4f}: greedy {r[0]:.3f}{f_s})", flush=True)
        restore_state(model, best[1])
    os.makedirs(args.out, exist_ok=True)
    merge(model, f"{args.model}/model.safetensors", f"{args.out}/model.safetensors")
    shutil.copy(f"{args.model}/config.json", f"{args.out}/config.json")
    print("merged weights written to", args.out, flush=True)


if __name__ == "__main__":
    main()
