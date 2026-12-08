# STATUS 290 analysis: per-turn prompt_ms growth curves, A (old cap 65536) vs B (new default 262144).
import json, glob, statistics, collections

turns = collections.defaultdict(list)   # (arm, turn) -> [prompt_ms,...]
pn = collections.defaultdict(list)      # (arm, turn) -> [prompt_n,...]
pred = collections.defaultdict(list)    # (arm, turn) -> pred_ms
for f in glob.glob(r"J:\ShadowZero\target\bench\pleturn290-*.jsonl"):
    tag = f.split("pleturn290-")[1].split(".")[0]
    arm = "A" if tag.startswith("A") else ("B" if tag.startswith("B") else tag[:2])
    for line in open(f):
        r = json.loads(line)
        turns[(arm, r["turn"])].append(r["prompt_ms"])
        pn[(arm, r["turn"])].append(r["prompt_n"])
        pred[(arm, r["turn"])].append(r["pred_ms"])

print("turn  prompt_n  A prompt_ms (all reps)          B prompt_ms (all reps)          A mean   B mean   delta%")
for t in range(6):
    a = turns[("A", t)]; b = turns[("B", t)]
    am = statistics.mean(a) if a else 0; bm = statistics.mean(b) if b else 0
    d = (bm - am) / am * 100 if am else 0
    print(f"{t:>4}  {pn[('A',t)][0]:>8}  {str([round(x) for x in a]):<28} {str([round(x) for x in b]):<28} {am:7.0f} {bm:7.0f} {d:+7.1f}")
print("\nchat total prompt_ms per session (sum of 6 turns):")
tot = collections.defaultdict(float)
for f in glob.glob(r"J:\ShadowZero\target\bench\pleturn290-*.jsonl"):
    tag = f.split("pleturn290-")[1].split(".")[0]
    s = sum(json.loads(l)["prompt_ms"] for l in open(f))
    tot[tag] = s
for k in sorted(tot): print(f"  {k:>4}: {tot[k]:9.0f} ms")
wa = [v for k, v in tot.items() if k[0] == "A" and len(k) == 2]
wb = [v for k, v in tot.items() if k[0] == "B" and len(k) == 2]
print(f"A wall-session mean {statistics.mean(wa):.0f} ms vs B {statistics.mean(wb):.0f} ms = {(statistics.mean(wb)-statistics.mean(wa))/statistics.mean(wa)*100:+.1f}%")
