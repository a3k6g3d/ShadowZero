import re, statistics, glob

def decode_runs(path):
    """Yield (session_kind, decode_tps) from a kv_ram_client console log."""
    out = []
    txt = open(path, encoding="utf-8", errors="replace").read()
    for m in re.finditer(r"(long|short)\s+#\d+:.*?decode \d+ tok at ([\d.]+) tok/s", txt):
        out.append((m.group(1), float(m.group(2))))
    return out

# The run log interleaves the client output; parse the run log itself instead.
txt = open(r"J:\ShadowZero\target\bench\hostdelay307-run.log", encoding="utf-8", errors="replace").read()
lines = txt.splitlines()
sessions = []   # list of (arm_label, [(kind,tps)...])
cur = None
for ln in lines:
    m = re.search(r"session ([AB]) \(delay (\d+) us\): starting", ln)
    if m:
        cur = (f"{m.group(1)} d{m.group(2)}", [])
        sessions.append(cur)
        continue
    m = re.search(r"(long|short)\s+#\d+:.*?decode \d+ tok at ([\d.]+) tok/s", ln)
    if m and cur:
        cur[1].append((m.group(1), float(m.group(2))))

print("sessions found:", len(sessions))
for label, runs in sessions:
    dec = [t for _, t in runs]
    print(f"{label}: n={len(dec)} mean={statistics.mean(dec):.2f} min={min(dec):.1f} max={max(dec):.1f} runs={[round(x,1) for x in dec]}")

# A-B-B-A: sessions 0,3 = A(0us), 1,2 = B(150us)
A = [t for label, runs in sessions if label.startswith("A") for t in [x for _, x in runs]]
B = [t for label, runs in sessions if label.startswith("B") for t in [x for _, x in runs]]
print(f"ALL A: n={len(A)} mean={statistics.mean(A):.2f}")
print(f"ALL B: n={len(B)} mean={statistics.mean(B):.2f}")
print(f"B vs A: {100*(statistics.mean(B)/statistics.mean(A)-1):+.1f}%")

# Warm comparison: drop each session's first run (cold page cache / cold JIT)
Aw = [t for label, runs in sessions if label.startswith("A") for t in [x for _, x in runs][2:]]
Bw = [t for label, runs in sessions if label.startswith("B") for t in [x for _, x in runs][2:]]
print(f"WARM A (drop first rep): n={len(Aw)} mean={statistics.mean(Aw):.2f}")
print(f"WARM B (drop first rep): n={len(Bw)} mean={statistics.mean(Bw):.2f}")
print(f"WARM B vs A: {100*(statistics.mean(Bw)/statistics.mean(Aw)-1):+.1f}%")

# long-only (60k-prompt runs, where speculation pressure is highest)
Al = [t for label, runs in sessions if label.startswith("A") for k, t in runs if k == "long"]
Bl = [t for label, runs in sessions if label.startswith("B") for k, t in runs if k == "long"]
print(f"LONG A: n={len(Al)} mean={statistics.mean(Al):.2f}")
print(f"LONG B: n={len(Bl)} mean={statistics.mean(Bl):.2f}")
print(f"LONG B vs A: {100*(statistics.mean(Bl)/statistics.mean(Al)-1):+.1f}%")

# vtime lines from each session's err log
for p in sorted(glob.glob(r"J:\ShadowZero\target\bench\hostdelay307-srv*.txt.err")):
    vl = [l for l in open(p, encoding="utf-8", errors="replace") if l.startswith("vtime:")]
    print(f"\n{p.split(chr(92))[-1]}: {len(vl)} vtime lines")
    for l in vl[-3:]:
        print("  " + l.strip())
