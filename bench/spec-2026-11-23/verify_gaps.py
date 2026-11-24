import sqlite3
import sys
from collections import defaultdict

db = sqlite3.connect(r'J:\ShadowZero\bench\nsys-verify214.sqlite')
c = db.cursor()
names = {r[0]: r[1] for r in c.execute("select id, value from StringIds")}
ks = c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
ms = c.execute("select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=1 order by start").fetchall()


def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


K = merge([(k[0], k[1]) for k in ks])
C = merge([(m[0], m[1]) for m in ms])
span = ks[-1][1] - ks[0][0]
kt = sum(e - s for s, e in K)
ct = sum(e - s for s, e in C)
both = 0
j = 0
for s, e in K:
    while j < len(C) and C[j][1] <= s:
        j += 1
    for s2, e2 in C[j:]:
        if s2 >= e:
            break
        both += max(0, min(e, e2) - max(s, s2))
print("whole capture span %.1f s: kernel busy %.1f%%, H2D busy %.1f%%, both %.1f%%, neither %.1f%%, copy-with-no-kernel %.1f%%; H2D bytes %.1f GB"
      % (span / 1e9, 100 * kt / span, 100 * ct / span, 100 * both / span, 100 * (span - kt - ct + both) / span,
         100 * (ct - both) / span, sum(m[2] for m in ms) / 1e9))
gaps = defaultdict(lambda: [0, 0.0])
for a, b in zip(K, K[1:]):
    g = (b[0] - a[1]) / 1e6
    key = '<0.05' if g < 0.05 else '0.05-0.5' if g < 0.5 else '0.5-2' if g < 2 else '2-10' if g < 10 else '10-100' if g < 100 else '100+'
    gaps[key][0] += 1
    gaps[key][1] += g
for key in ['<0.05', '0.05-0.5', '0.5-2', '2-10', '10-100', '100+']:
    print("gaps %-9s ms: %7d gaps, %8.0f ms" % (key, gaps[key][0], gaps[key][1]))
api = c.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
at, ac = defaultdict(float), defaultdict(int)
for s, e, n in api:
    at[names[n]] += (e - s) / 1e6
    ac[names[n]] += 1
print("--- host CUDA API time ---")
for n, v in sorted(at.items(), key=lambda x: -x[1])[:8]:
    print("%-36s %8.0f ms %8d calls" % (n, v, ac[n]))
