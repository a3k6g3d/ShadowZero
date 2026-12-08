"""Per-prompt windows for the prompt282 profile: split the kernel timeline into passes at
gaps > 3 s, then report busy/copy/neither and the big gaps inside each pass with the CUDA
API calls that overlap them.

  python bench/agent-2026-12-03/pass282.py J:/ShadowZero/bench/nsys-prompt282.sqlite
"""
import sqlite3, sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1])
c = db.cursor()
names = {r[0]: r[1] for r in c.execute("select id,value from StringIds")}
ks = c.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
ms = c.execute("select start,end,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
api = c.execute("select start,end,nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()


def merge(iv):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def tot(iv):
    return sum(e - s for s, e in iv)


def inter(a, b):
    i = j = r = 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            r += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return r


# split the kernels into passes at GPU idle gaps > 3 s
starts = [0] + [i for i in range(1, len(ks)) if ks[i][0] - ks[i - 1][1] > 3e9]
groups = [ks[a:b] for a, b in zip(starts, starts[1:] + [len(ks)])]
big = [g for g in groups if len(g) >= 300]
print(f"{len(groups)} passes, {len(big)} of 300+ kernels; total kernel span {sum(g[-1][1]-g[0][0] for g in big)/1e9:.2f} s")
for gi, g in enumerate(big):
    t0, t1 = g[0][0], g[-1][1]
    K = merge([(k[0], k[1]) for k in g])
    M = merge([(m[0], m[1]) for m in ms if m[3] == 1 and m[1] > t0 and m[0] < t1 and m[0] >= t0 and m[1] <= t1])
    W = t1 - t0
    k, m, both = tot(K), tot(M), inter(K, M)
    h2d = sum(x[2] for x in ms if x[3] == 1 and x[0] >= t0 and x[1] <= t1)
    print(f"\npass {gi}: {len(g)} kernels window {W/1e9:.2f} s: kernel busy {100*k/W:.1f}%, H2D {100*m/W:.1f}%, "
          f"both {100*both/W:.1f}%, neither {100*(W-k-m+both)/W:.1f}%, H2D bytes {h2d/1e9:.1f} GB")
    d, n = defaultdict(float), defaultdict(int)
    for s, e, nm in g:
        d[names.get(nm, nm)] += e - s
        n[names.get(nm, nm)] += 1
    tk = sum(d.values())
    for nm, v in sorted(d.items(), key=lambda x: -x[1])[:8]:
        print(f"  {nm[:34]:34s} {v/1e6:7.0f} ms {100*v/tk:5.1f}% {n[nm]:6d} launches")
    gaps = [(K[i][1], K[i+1][0]) for i in range(len(K)-1) if K[i+1][0] - K[i][1] > 2e6]
    tg = sum(b - a for a, b in gaps)
    print(f"  in-pass gaps >2 ms: {len(gaps)}, total {tg/1e6:.0f} ms")
    for a, b in sorted(gaps, key=lambda x: x[1]-x[0], reverse=True)[:8]:
        calls = [(names.get(nm, nm), (min(e, b) - max(s, a)) / 1e6) for s, e, nm in api if e > a and s < b and e - s > 500000]
        cp = sum(max(0, min(e, b) - max(s, a)) for s, e, _, _ in [(x[0], x[1], x[2], x[3]) for x in ms]) / (b - a)
        print(f"    t={(a-t0)/1e6:8.0f} gap {(b-a)/1e6:7.1f} ms copyfrac {cp:.2f} | " +
              "; ".join(f"{x[0]} {x[1]:.1f} ms" for x in calls[:4] if 'cuLaunch' not in x[0] and 'MemcpyAsync' not in x[0] and 'cuGraphLaunch' not in x[0] and 'cuStreamWaitEvent' not in x[0] and 'cuEventRecord' not in x[0] and 'cuMemset' not in x[0]) or '-')
