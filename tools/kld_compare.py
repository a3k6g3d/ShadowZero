#!/usr/bin/env python3
"""Compare two binary logit dumps (`SZLOGIT1` from `shadowzero ppl --kld-out`, or `_logits_` from llama.cpp/RustingStrata).

Usage:
    python tools/kld_compare.py base.bin new.bin [--max-kld 0.01] [--quiet]

Exit status: 0 when byte-identical or mean KLD <= --max-kld, else 1.
"""

import argparse
import struct
import sys

import numpy as np


def read_header(f):
    magic = f.read(8)
    if magic == b"SZLOGIT1":
        n_scored, nv = struct.unpack("<II", f.read(8))
        ids = np.frombuffer(f.read(4 * (n_scored + 1)), dtype="<u4")
        return "sz", n_scored, nv, 1, ids
    if magic == b"_logits_":
        n, nv, nch = struct.unpack("<III", f.read(12))
        ids = np.frombuffer(f.read(4 * n * nch), dtype="<u4")
        return "llama", n, nv, nch, ids
    sys.exit(f"{f.name}: unknown magic {magic!r} (expected b'SZLOGIT1' or b'_logits_')")


def iter_rows(f, fmt, n, nv, nch, ids):
    if fmt == "sz":
        row_bytes = 8 + 2 * nv
        for i in range(n):
            raw = f.read(row_bytes)
            if len(raw) != row_bytes:
                sys.exit(f"{f.name}: truncated at row {i}")
            scale, offset = struct.unpack("<ff", raw[:8])
            q = np.frombuffer(raw[8:], dtype="<u2")
            yield i, scale, offset, q, int(ids[i + 1])
    else:
        first = n // 2
        per = n - 1 - first
        row_words = 4 + nv + (nv & 1)
        for c in range(nch):
            for i in range(per):
                raw = f.read(2 * row_words)
                if len(raw) != 2 * row_words:
                    sys.exit(f"{f.name}: truncated at chunk {c}, pos {i}")
                u = np.frombuffer(raw, dtype="<u2")
                scale = struct.unpack("<f", struct.pack("<I", int(u[0]) | (int(u[1]) << 16)))[0]
                offset = struct.unpack("<f", struct.pack("<I", int(u[2]) | (int(u[3]) << 16)))[0]
                q = u[4 : 4 + nv]
                yield c * per + i, scale, offset, q, int(ids[c * n + first + i + 1])


def same_bytes(a, b, chunk=1 << 20):
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(chunk), fb.read(chunk)
            if x != y:
                return False
            if not x:
                return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="baseline logit file (SZLOGIT1 or _logits_)")
    ap.add_argument("new", help="candidate logit file")
    ap.add_argument("--max-kld", type=float, default=0.01, help="maximum allowed mean KLD (default: 0.01)")
    ap.add_argument("--quiet", action="store_true", help="print compact one-line summary")
    args = ap.parse_args()

    same = same_bytes(args.base, args.new)
    with open(args.base, "rb") as fa, open(args.new, "rb") as fb:
        fa_fmt, na, nva, ncha, idsa = read_header(fa)
        fb_fmt, nb, nvb, nchb, idsb = read_header(fb)
        if (fa_fmt, na, nva, ncha) != (fb_fmt, nb, nvb, nchb):
            sys.exit(f"shape mismatch: {(fa_fmt, na, nva, ncha)} vs {(fb_fmt, nb, nvb, nchb)}")
        if not np.array_equal(idsa, idsb):
            sys.exit("scored token IDs differ between files")

        klds, top1, moved, worst, nll_a, nll_b = [], 0, 0, 0.0, 0.0, 0.0
        for (_, sa, oa, qa, tok), (_, sb, ob, qb, _) in zip(
            iter_rows(fa, fa_fmt, na, nva, ncha, idsa),
            iter_rows(fb, fb_fmt, nb, nvb, nchb, idsb),
        ):
            la = oa + qa.astype(np.float64) * sa
            lb = ob + qb.astype(np.float64) * sb
            pa = np.exp(la)
            pa_sum = float(np.sum(pa))
            if pa_sum > 0.0:
                pa = pa / pa_sum
                la_norm = la - np.log(pa_sum)
            else:
                la_norm = la
            pb = np.exp(lb)
            pb_sum = float(np.sum(pb))
            lb_norm = lb - np.log(pb_sum) if pb_sum > 0.0 else lb
            mask = pa > 1e-12
            klds.append(max(0.0, float(np.sum(pa[mask] * (la_norm[mask] - lb_norm[mask])))))
            top1 += int(np.argmax(la) == np.argmax(lb))
            if np.any(qa != qb):
                moved += 1
            nz = qa > 0
            if np.any(nz):
                worst = max(worst, float(np.max(np.abs(la[nz] - lb[nz]))))
            nll_a -= la_norm[tok]
            nll_b -= lb_norm[tok]

    n_rows = max(len(klds), 1)
    mean_kld = float(np.mean(klds)) if klds else 0.0
    max_kld = float(np.max(klds)) if klds else 0.0
    top1_pct = 100.0 * top1 / n_rows
    ppl_a = float(np.exp(nll_a / n_rows))
    ppl_b = float(np.exp(nll_b / n_rows))
    ppl_dp = 100.0 * (ppl_b - ppl_a) / ppl_a if ppl_a > 0.0 else 0.0
    passed = same or (np.isfinite(mean_kld) and mean_kld <= args.max_kld)

    if args.quiet:
        print(
            f"rows={n_rows} same={int(same)} mean_kld={mean_kld:.6f} max_kld={max_kld:.6f} "
            f"top1={top1_pct:.2f}% ppl={ppl_a:.4f}->{ppl_b:.4f} ({ppl_dp:+.3f}%) pass={int(passed)}"
        )
    else:
        print(f"Format:         {fa_fmt} ({n_rows} rows x {nva} vocab)")
        print(f"Byte-identical: {same}")
        print(f"Mean KLD:       {mean_kld:.6f} (limit {args.max_kld:.6f})")
        print(f"Max KLD:        {max_kld:.6f}")
        print(f"Top-1 agree:    {top1}/{n_rows} ({top1_pct:.2f}%)")
        print(f"Moved rows:     {moved}/{n_rows}")
        print(f"Max |dlogp|:    {worst:.5f}")
        print(f"PPL:            {ppl_a:.4f} -> {ppl_b:.4f} ({ppl_dp:+.3f}%)")
        print(f"Result:         {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
