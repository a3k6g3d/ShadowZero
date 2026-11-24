import sqlite3
import sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1] if len(sys.argv) > 1 else r'J:\ShadowZero\bench\nsys-verify214.sqlite')
c = db.cursor()
names = {r[0]: r[1] for r in c.execute("select id, value from StringIds")}
t, n = defaultdict(float), defaultdict(int)
rows = c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
for s, e, nm in rows:
    k = names.get(nm, nm)
    t[k] += e - s
    n[k] += 1
T = sum(t.values())
print("capture: %d kernel launches, total GPU kernel time %.1f ms" % (len(rows), T / 1e6))
for k, v in sorted(t.items(), key=lambda x: -x[1])[:20]:
    print("%-40s %8.1f ms %5.1f%% %7d launches %8.1f us each" % (k, v / 1e6, 100 * v / T, n[k], v / n[k] / 1e3))
print("--- families ---")
fam = defaultdict(float)
for k, v in t.items():
    key = k.split('_')[0] if not k.startswith('void ') else k.split('_')[1]
    fam[key] += v
for k, v in sorted(fam.items(), key=lambda x: -x[1])[:12]:
    print("%-24s %8.1f ms %5.1f%%" % (k, v / 1e6, 100 * v / T))
