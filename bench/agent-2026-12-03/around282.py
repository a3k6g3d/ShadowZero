"""For the biggest GPU gap of each prompt pass in the prompt282 export: the 12 kernels
before and after the gap, and every CUDA API call in the gap (any length), grouped.

  python bench/agent-2026-12-03/around282.py J:/ShadowZero/bench/nsys-prompt282.sqlite
"""
import sqlite3, sys
from collections import Counter

db = sqlite3.connect(sys.argv[1])
c = db.cursor()
names = {r[0]: r[1] for r in c.execute("select id,value from StringIds")}
ks = c.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
api = c.execute("select start,end,nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()

starts = [0] + [i for i in range(1, len(ks)) if ks[i][0] - ks[i - 1][1] > 3e9]
groups = [ks[a:b] for a, b in zip(starts, starts[1:] + [len(ks)])]
big = [g for g in groups if len(g) >= 300]
for gi, g in enumerate(big):
    idx = max(range(len(g) - 1), key=lambda i: g[i + 1][0] - g[i][1])
    a, b = g[idx][1], g[idx + 1][0]
    if b - a < 500e6:
        continue
    print(f"=== pass {gi}: biggest gap {(b-a)/1e6:.0f} ms at t={(a-g[0][0])/1e6:.0f} ms into pass ===")
    for k in g[max(0, idx-11):idx+1]:
        print(f"   before: {names.get(k[2],'')[:44]:44s} dur {(k[1]-k[0])/1e6:7.2f} ms")
    for k in g[idx+1:idx+13]:
        print(f"   after : {names.get(k[2],'')[:44]:44s} dur {(k[1]-k[0])/1e6:7.2f} ms")
    calls = Counter()
    tot = Counter()
    for s, e, nm in api:
        if e > a and s < b:
            n = names.get(nm, str(nm))
            calls[n] += 1
            tot[n] += (min(e, b) - max(s, a)) / 1e6
    print("   API calls inside the gap (count, total overlapped ms):")
    for n, v in tot.most_common(12):
        print(f"     {n[:44]:44s} {calls[n]:6d} calls {v:9.1f} ms")
