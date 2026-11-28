"""Binary utilities for ShadowZero residual traces (.sztr) and steering specs (.szst).

Usage:
  python tools/steer_tool.py inspect <file.sztr|file.szst>
  python tools/steer_tool.py diff --pos pos.sztr --neg neg.sztr --out steer.szst [--layers 20,24,28] [--scale 1.0] [--normalize]
  python tools/steer_tool.py self-test
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import tempfile
from collections import defaultdict

STEER_MAGIC = b"SZST"
TRACE_MAGIC = b"SZTR"
FORMAT_VER = 1


def read_sztr(path: str) -> tuple[int, list[tuple[int, int, list[float]]]]:
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 12 or data[:4] != TRACE_MAGIC:
        raise ValueError(f"{path}: invalid SZTR header")
    ver, hidden = struct.unpack_from("<II", data, 4)
    if ver != FORMAT_VER or hidden == 0:
        raise ValueError(f"{path}: unsupported SZTR version={ver} hidden={hidden}")
    rec_bytes = 8 + hidden * 4
    rem = len(data) - 12
    if rem % rec_bytes != 0:
        raise ValueError(f"{path}: truncated SZTR record")
    n = rem // rec_bytes
    records: list[tuple[int, int, list[float]]] = []
    vec_fmt = f"<{hidden}f"
    for i in range(n):
        off = 12 + i * rec_bytes
        layer, pos = struct.unpack_from("<II", data, off)
        vec = list(struct.unpack_from(vec_fmt, data, off + 8))
        records.append((layer, pos, vec))
    return hidden, records


def write_sztr(path: str, hidden: int, records: list[tuple[int, int, list[float]]]) -> None:
    with open(path, "wb") as f:
        f.write(TRACE_MAGIC)
        f.write(struct.pack("<II", FORMAT_VER, hidden))
        vec_fmt = f"<{hidden}f"
        for layer, pos, vec in records:
            if len(vec) != hidden:
                raise ValueError(f"row len {len(vec)} != hidden {hidden}")
            f.write(struct.pack("<II", layer, pos))
            f.write(struct.pack(vec_fmt, *vec))


def read_szst(path: str) -> tuple[int, list[tuple[int, float, list[float]]]]:
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 16 or data[:4] != STEER_MAGIC:
        raise ValueError(f"{path}: invalid SZST header")
    ver, hidden, count = struct.unpack_from("<III", data, 4)
    if ver != FORMAT_VER or hidden == 0:
        raise ValueError(f"{path}: unsupported SZST version={ver} hidden={hidden}")
    rec_bytes = 8 + hidden * 4
    if len(data) != 16 + count * rec_bytes:
        raise ValueError(f"{path}: byte length mismatch")
    entries: list[tuple[int, float, list[float]]] = []
    vec_fmt = f"<{hidden}f"
    for i in range(count):
        off = 16 + i * rec_bytes
        layer, scale = struct.unpack_from("<If", data, off)
        vec = list(struct.unpack_from(vec_fmt, data, off + 8))
        entries.append((layer, scale, vec))
    return hidden, entries


def write_szst(path: str, hidden: int, entries: list[tuple[int, float, list[float]]]) -> None:
    with open(path, "wb") as f:
        f.write(STEER_MAGIC)
        f.write(struct.pack("<III", FORMAT_VER, hidden, len(entries)))
        vec_fmt = f"<{hidden}f"
        for layer, scale, vec in entries:
            if len(vec) != hidden:
                raise ValueError(f"entry len {len(vec)} != hidden {hidden}")
            f.write(struct.pack("<If", layer, scale))
            f.write(struct.pack(vec_fmt, *vec))


def vec_norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def read_sztr_merged(path: str) -> tuple[int, list[tuple[int, int, list[float]]]]:
    """Read `<path>` and/or `<path>.stage1` (for dual-GPU stage traces) and merge records cleanly."""
    candidates = [p for p in (path, f"{path}.stage1") if os.path.exists(p)]
    if not candidates:
        raise FileNotFoundError(f"neither {path} nor {path}.stage1 exists")
    hidden: int | None = None
    merged: list[tuple[int, int, list[float]]] = []
    for p in candidates:
        h, recs = read_sztr(p)
        if hidden is None:
            hidden = h
        elif hidden != h:
            raise ValueError(f"{p}: hidden mismatch ({h} != {hidden})")
        merged.extend(recs)
    assert hidden is not None
    return hidden, merged


def mean_by_layer(
    hidden: int,
    records: list[tuple[int, int, list[float]]],
    last_n: int = 0,
) -> dict[int, list[float]]:
    by_layer: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    for layer, pos, vec in records:
        by_layer[layer].append((pos, vec))
    means: dict[int, list[float]] = {}
    for layer, items in by_layer.items():
        if last_n > 0 and len(items) > last_n:
            items = items[-last_n:]
        acc = [0.0] * hidden
        for _pos, vec in items:
            for j in range(hidden):
                acc[j] += vec[j]
        cnt = len(items)
        means[layer] = [s / cnt for s in acc]
    return means


def cmd_inspect(path: str) -> None:
    if os.path.exists(path):
        with open(path, "rb") as f:
            magic = f.read(4)
    elif os.path.exists(f"{path}.stage1"):
        magic = TRACE_MAGIC
    else:
        raise FileNotFoundError(path)

    if magic == TRACE_MAGIC:
        hidden, recs = read_sztr_merged(path)
        by_layer: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
        for l, p, v in recs:
            by_layer[l].append((p, v))
        print(f"SZTR trace: hidden={hidden}, total_records={len(recs)}, layers={len(by_layer)}")
        for l in sorted(by_layer):
            items = by_layer[l]
            norms = [vec_norm(v) for _, v in items]
            pos_min = min(p for p, _ in items)
            pos_max = max(p for p, _ in items)
            print(
                f"  layer {l:>2}: count={len(items):>5} pos={pos_min}..{pos_max} "
                f"mean_norm={sum(norms)/len(norms):.4f}"
            )
    elif magic == STEER_MAGIC:
        hidden, entries = read_szst(path)
        print(f"SZST steer: hidden={hidden}, entries={len(entries)}")
        for l, s, v in entries:
            print(f"  layer {l:>2}: scale={s:.4f} norm={vec_norm(v):.4f}")
    else:
        raise ValueError(f"{path}: unknown magic {magic!r}")


def cmd_diff(args: argparse.Namespace) -> None:
    h_pos, pos_recs = read_sztr_merged(args.pos)
    h_neg, neg_recs = read_sztr_merged(args.neg)
    if h_pos != h_neg:
        raise ValueError(f"hidden mismatch: pos={h_pos}, neg={h_neg}")
    last_n = getattr(args, "last_n", 0) or 0
    pos_means = mean_by_layer(h_pos, pos_recs, last_n=last_n)
    neg_means = mean_by_layer(h_neg, neg_recs, last_n=last_n)
    shared = sorted(set(pos_means) & set(neg_means))
    if args.layers:
        wanted = {int(x.strip()) for x in args.layers.split(",") if x.strip()}
        chosen = [l for l in shared if l in wanted]
    else:
        chosen = shared
    if not chosen:
        raise ValueError("no matching layers found between pos and neg traces")

    entries: list[tuple[int, float, list[float]]] = []
    for l in chosen:
        mp, mn = pos_means[l], neg_means[l]
        diff = [mp[i] - mn[i] for i in range(h_pos)]
        nrm = vec_norm(diff)
        if nrm > 0.0 and args.normalize:
            diff = [x / nrm for x in diff]
        entries.append((l, float(args.scale), diff))
    write_szst(args.out, h_pos, entries)
    print(f"Wrote {len(entries)} layer(s) (hidden={h_pos}) to {args.out}")


def cmd_self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="sz_steer_py_") as tmp:
        p_pos = os.path.join(tmp, "pos.sztr")
        p_neg = os.path.join(tmp, "neg.sztr")
        p_out = os.path.join(tmp, "steer.szst")
        # Include stage0 (layer 20) + stage1 (layer 36) and test --last-n filtering
        write_sztr(p_pos, 4, [(20, 0, [100.0, 0.0, 0.0, 0.0]), (20, 1, [3.0, 0.0, 4.0, 0.0]), (20, 2, [5.0, 0.0, 4.0, 0.0])])
        write_sztr(f"{p_pos}.stage1", 4, [(36, 1, [2.0, 0.0, 0.0, 0.0]), (36, 2, [4.0, 0.0, 0.0, 0.0])])
        write_sztr(p_neg, 4, [(20, 0, [1.0, 0.0, 1.0, 0.0])])
        write_sztr(f"{p_neg}.stage1", 4, [(36, 0, [1.0, 0.0, 0.0, 0.0])])
        ns = argparse.Namespace(pos=p_pos, neg=p_neg, out=p_out, layers="20,36", scale=0.5, normalize=True, last_n=2)
        cmd_diff(ns)
        hidden, entries = read_szst(p_out)
        assert hidden == 4 and len(entries) == 2
        l0, scale0, vec0 = entries[0]
        assert l0 == 20 and abs(scale0 - 0.5) < 1e-6
        expected = 1.0 / math.sqrt(2.0)
        assert abs(vec0[0] - expected) < 1e-5 and abs(vec0[2] - expected) < 1e-5
        l1, _scale1, vec1 = entries[1]
        assert l1 == 36 and abs(vec1[0] - 1.0) < 1e-5
        cmd_inspect(p_pos)
        cmd_inspect(p_out)
    print("STEER_TOOL_SELF_TEST_OK")


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect and build ShadowZero residual trace/steer files")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a .sztr or .szst file")
    p_ins.add_argument("path")

    p_diff = sub.add_parser("diff", help="Compute mean(pos) - mean(neg) per layer into .szst")
    p_diff.add_argument("--pos", required=True)
    p_diff.add_argument("--neg", required=True)
    p_diff.add_argument("--out", required=True)
    p_diff.add_argument("--layers", default="")
    p_diff.add_argument("--scale", type=float, default=1.0)
    p_diff.add_argument("--last-n", type=int, default=0, help="Only average the last K positions per layer (0 = all)")
    p_diff.add_argument("--normalize", action="store_true")

    sub.add_parser("self-test", help="Run synthetic round-trip self-test")

    args = ap.parse_args()
    if args.cmd == "inspect":
        cmd_inspect(args.path)
    elif args.cmd == "diff":
        cmd_diff(args)
    elif args.cmd == "self-test":
        cmd_self_test()
    return 0


if __name__ == "__main__":
    sys.exit(main())
