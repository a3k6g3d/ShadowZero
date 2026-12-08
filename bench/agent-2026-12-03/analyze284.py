import json, glob, statistics

files = sorted(glob.glob(r"J:\ShadowZero\target\bench\plerep284-*.jsonl"))
groups = {"A": [], "B": []}
for f in files:
    tag = f.split("plerep284-")[1].split(".")[0]
    arm = tag[0]
    reps = [json.loads(l) for l in open(f)]
    cold = reps[0]["prompt_ms"]
    steady = [r["prompt_ms"] for r in reps[4:]]
    warm_all = [r["prompt_ms"] for r in reps[1:]]
    groups[arm].append((tag, cold, statistics.mean(steady), statistics.mean(warm_all), reps))
    print(f"{tag}: cold {cold:8.1f}  steady(reps4-7) {statistics.mean(steady):8.1f}  warm(1-7) {statistics.mean(warm_all):8.1f}  " +
          " ".join(f"{r['prompt_ms']/1000:.2f}" for r in reps))

for arm in ("A", "B"):
    g = groups[arm]
    print(f"\n{arm} ({len(g)} sessions): steady means {[round(x[2],1) for x in g]}")
    print(f"{arm} steady grand mean: {statistics.mean([x[2] for x in g]):.1f} ms")
    print(f"{arm} cold  grand mean : {statistics.mean([x[1] for x in g]):.1f} ms")

if groups["A"] and groups["B"]:
    a = statistics.mean([x[2] for x in groups["A"]])
    b = statistics.mean([x[2] for x in groups["B"]])
    print(f"\nsteady B vs A: {b:.1f} vs {a:.1f} = {100*(b-a)/a:+.1f}%")

# hashes: same prompt should give same first-token greedy; content varies with GPU nondeterminism
for arm in ("A", "B"):
    hs = set()
    for _, _, _, _, reps in groups[arm]:
        hs.add(reps[-1]["hash"])
    print(f"{arm} last-rep hashes: {sorted(hs)}")
