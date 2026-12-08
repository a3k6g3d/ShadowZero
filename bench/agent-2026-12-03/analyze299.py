import json, statistics, glob, os
os.chdir(r"J:\ShadowZero")
# part A
for tag in ("299S1", "299S2"):
    for line in open(rf"target\bench\pleab285-{tag}.jsonl"):
        d = json.loads(line)
        print(tag, "prompt_ms", round(d["prompt_ms"], 1), "pred_ms", round(d["pred_ms"], 1), "hash", d["hash"])
# part B
rows = {}
for f in glob.glob(r"target\bench\pleturn290-299*.jsonl"):
    arm = os.path.basename(f).split("-")[1].replace(".jsonl", "").replace("299", "")
    rows[arm] = [json.loads(l) for l in open(f)]
for t in range(6):
    on = [rows[a][t]["prompt_ms"] for a in ("ON0", "ON3")]
    x = [rows[a][t]["prompt_ms"] for a in ("X1", "X2")]
    mo, mx = statistics.mean(on), statistics.mean(x)
    print(f"turn{t}: ON {mo:.1f} ({on[0]:.1f}/{on[1]:.1f}) X {mx:.1f} ({x[0]:.1f}/{x[1]:.1f}) {(mo/mx-1)*100:+.1f}%  hashes {[rows[a][t]['hash'] for a in ('ON0','ON3','X1','X2')]}")
onp = [statistics.mean([rows[a][t]["pred_ms"] for t in range(6)]) for a in ("ON0", "ON3")]
xp = [statistics.mean([rows[a][t]["pred_ms"] for t in range(6)]) for a in ("X1", "X2")]
print("pred_ms mean/turn ON", f"{statistics.mean(onp):.1f} X {statistics.mean(xp):.1f} {(statistics.mean(onp)/statistics.mean(xp)-1)*100:+.1f}%")
