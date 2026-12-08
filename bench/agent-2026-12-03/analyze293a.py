# STATUS 293a analysis: full pre-touch (24.4 GiB) A/B vs cold A.
# Tags WA/B 0..3, A-B-B-A x2.  Reports prompt_ms + pred_ms per arm (pred_ms matters:
# pre-touching 24.4 GiB may evict the expert cache and slow decode).
import json, glob, statistics, re, os

os.chdir(r"J:\ShadowZero")
rows = {}
for f in sorted(glob.glob(r"target\bench\pleab285-W[AB][0-7].jsonl")):
    tag = os.path.basename(f).replace("pleab285-", "").replace(".jsonl", "")
    rows[tag] = json.loads(open(f).read().strip())

order = ["WA0", "WB1", "WB2", "WA3", "WA4", "WB5", "WB6", "WA7"]
print("session  prompt_n  prompt_ms   pred_ms  wall_s  hash")
for t in order:
    r = rows[t]
    print(f"{t:8} {r['prompt_n']:8} {r['prompt_ms']:10.1f} {r['pred_ms']:8.1f} {r['wall_s']:7.2f}  {r['hash']}")

A = [rows[t]["prompt_ms"] for t in order if t[1] == "A"]
B = [rows[t]["prompt_ms"] for t in order if t[1] == "B"]
PA = [rows[t]["pred_ms"] for t in order if t[1] == "A"]
PB = [rows[t]["pred_ms"] for t in order if t[1] == "B"]
print(f"\nA cold    prompt_ms: {A} mean {statistics.mean(A):.1f}")
print(f"B warm24G prompt_ms: {B} mean {statistics.mean(B):.1f}")
d = statistics.mean(B) - statistics.mean(A)
print(f"delta B-A: {d:+.1f} ms ({100*d/statistics.mean(A):+.1f}%)")
print(f"A pred_ms: {PA} mean {statistics.mean(PA):.1f}")
print(f"B pred_ms: {PB} mean {statistics.mean(PB):.1f}")

# warm-read lines from the run log (GiB read + free RAM + seconds)
log = open(r"target\bench\plewarm293-run.log", errors="replace").read()
for m in re.finditer(r".*warm293.*", log):
    print(m.group(0))
