"""For the mega GPU gaps (>100 ms) in the prompt282 export: the exact kernels around each,
the CUDA API calls overlapping them (>5 ms, all names), and H2D copies inside.

  python bench/agent-2026-12-03/mega282.py J:/ShadowZero/bench/nsys-prompt282.sqlite
"""
import sqlite3, sys

db = sqlite3.connect(sys.argv[1])
c = db.cursor()
names = {r[0]: r[1] for r in c.execute("select id,value from StringIds")}
ks = c.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
api = c.execute("select start,end,nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()
ms = c.execute("select start,end,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()

starts = [0] + [i for i in range(1, len(ks)) if ks[i][0] - ks[i - 1][1] > 3e9]
groups = [ks[a:b] for a, b in zip(starts, starts[1:] + [len(ks)])]
big = [g for g in groups if len(g) >= 300]
for gi, g in enumerate(big):
    print(f"=== pass {gi} ({len(g)} kernels) ===")
    gaps = [(g[i][1], g[i+1][0], names.get(g[i][2], ''), names.get(g[i+1][2], ''))
            for i in range(len(g)-1) if g[i+1][0] - g[i][1] > 100e6]
    for a, b, na, nb in gaps:
        calls = {}
        for s, e, nm in api:
            if e > a and s < b and e - s > 5e6:
                n = names.get(nm, str(nm))
                ov = (min(e, b) - max(s, a)) / 1e6
                calls[n] = max(calls.get(n, 0), ov)
        top = sorted(calls.items(), key=lambda x: -x[1])[:6]
        cp = [(x[2], (min(x[1], b) - max(x[0], a)) / 1e6, x[3]) for x in ms if x[1] > a and x[0] < b and x[1] - x[0] > 5e6]
        print(f"t={(a-g[0][0])/1e6:8.0f} gap {(b-a)/1e6:8.1f} ms: {na[:40]} -> {nb[:40]}")
        print(f"    api: " + "; ".join(f"{n} {v:.1f} ms" for n, v in top if 'cuLaunch' not in n and 'cuGraphLaunch' not in n and 'cuMemcpyAsync' not in n and 'cuMemcpyHtoDAsync' not in n and 'cuStreamWaitEvent' not in n and 'cuEventRecord' not in n or v > 50))
        if cp:
            print(f"    copies: " + "; ".join(f"{by/1e6:.0f} MB {ov:.1f} ms kind {k}" for by, ov, k in cp[:6]))
