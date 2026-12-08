import glob, json, statistics

rows = []
for f in sorted(glob.glob(r"J:\ShadowZero\target\bench\pleab285-N[A-Z][0-9]*.jsonl")):
    d = json.load(open(f))
    rows.append(d)

X = [d for d in rows if "X" in d["tag"]]
B = [d for d in rows if "B" in d["tag"]]
print(f"n X={len(X)} B={len(B)}")
for d in sorted(rows, key=lambda d: int(d["tag"][2:])):
    print(f"{d['tag']:6} prompt_n {d['prompt_n']} prompt_ms {d['prompt_ms']:10.1f} pred_ms {d['pred_ms']:7.1f} wall {d['wall_s']:6.2f} hash {d['hash']}")
mx = statistics.mean(d["prompt_ms"] for d in X)
mb = statistics.mean(d["prompt_ms"] for d in B)
print(f"X (tier OFF =0) mean {mx:10.1f}  min {min(d['prompt_ms'] for d in X):8.1f} max {max(d['prompt_ms'] for d in X):8.1f}")
print(f"B (default ON)   mean {mb:10.1f}  min {min(d['prompt_ms'] for d in B):8.1f} max {max(d['prompt_ms'] for d in B):8.1f}")
print(f"delta {(mb-mx)/mx*100:+.1f}%")
px = statistics.mean(d["pred_ms"] for d in X); pb = statistics.mean(d["pred_ms"] for d in B)
print(f"pred means X {px:.1f} B {pb:.1f}")
hs = set(d["hash"] for d in rows)
print("hashes:", hs)
