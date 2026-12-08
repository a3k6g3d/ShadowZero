"""Group pleab282-client.jsonl by arm: reps run A-B-B-A x2 -> lines 0-3 A, 4-7 B, 8-11 B, 12-15 A,
16-19 A, 20-23 B, 24-27 B, 28-31 A. Prints mean/median prompt_s and pred_s per tag per arm."""
import json, statistics

rows = [json.loads(l) for l in open(r"J:\ShadowZero\target\bench\pleab282-client.jsonl", encoding="ascii")]
arm = ["A" if (i // 4) in (0, 3, 4, 7) else "B" for i in range(len(rows))]

for tag in ("p1", "p2", "p3", "decode200"):
    for a in ("A", "B"):
        vals, pred, hashes = [], [], []
        for r, ar in zip(rows, arm):
            if r["tag"] == tag and ar == a:
                vals.append(r["prompt_s"] if tag != "decode200" else r["pred_s"])
                pred.append(r["pred_n"])
                hashes.append(r["hash"])
        print(f"{tag} {a}: mean {statistics.mean(vals):.2f} median {statistics.median(vals):.2f} "
              f"n {len(vals)} pred_n {pred} hashes {sorted(set(hashes))}")
