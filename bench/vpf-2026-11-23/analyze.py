"""Per arm of vpf_ab.py speed: the engine's own speculation lines summed (passes, tokens, drafting / checking seconds) -> ms a check pass, tokens a pass, tok/s of decode
time; the long (300-token, >1000-token prompt) and short requests together.  python analyze.py"""
import glob, os, re
from collections import defaultdict

OUT = "J:/ShadowZero/target/bench/vpf-2026-11-23"
pat = re.compile(r"speculation: (\d+) passes .*?, (\d+) of (\d+) drafted tokens accepted, (\d+) tokens in ([\d.]+) s\s+\(drafting ([\d.]+) s, checking ([\d.]+) s, rolling back ([\d.]+) s\)")
agg = defaultdict(lambda: [0] * 7)
for f in sorted(glob.glob(f"{OUT}/*_[0-9].srv.err")):
    arm = re.sub(r"_\d$", "", os.path.basename(f)[:-len(".srv.err")])
    for line in open(f, encoding="utf-8", errors="replace"):
        m = pat.search(line)
        if m and int(m.group(4)) >= 300:
            p, acc, dr, n, t, td, tc, tr = m.groups()
            a = agg[arm]
            for i, v in enumerate((int(p), int(acc), int(dr), int(n), float(td), float(tc), float(tr))):
                a[i] += v
for arm in ("base", "vpf", "vpf_m2"):
    p, acc, dr, n, td, tc, tr = agg[arm]
    if p:
        print(f"{arm:7s} {p} passes, {n} tokens, {n / p:.2f} tok/pass, {acc / max(dr, 1) * 100:.1f}% accepted; drafting {td:.2f} s ({td / p * 1e3:.2f} ms/pass), "
              f"checking {tc:.2f} s ({tc / p * 1e3:.2f} ms/pass), rollback {tr:.2f} s; {n / (td + tc + tr):.1f} tok/s of decode time")
