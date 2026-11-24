import sqlite3
from collections import defaultdict

db = sqlite3.connect(r'J:\ShadowZero\bench\nsys-verify214.sqlite')
c = db.cursor()
names = {r[0]: r[1] for r in c.execute("select id, value from StringIds")}
ms = c.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
ks = c.execute("select start, end from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()

# the dense decode window (the one with 576588 activities, ~12.35 s)
t0, t1 = None, None
acts = sorted([k[0] for k in ks] + [m[0] for m in ms])
# rebuild the big window: find the largest span with <2s gaps
segs = sorted([(s, e) for s, e in ks] + [(s, e) for s, e, b, ck in ms if ck in (1, 3) and e > s])
cur = [segs[0][0], segs[0][1]]
wins = []
for s, e in segs[1:]:
    if s - cur[1] > 2e9:
        wins.append(tuple(cur))
        cur = [s, e]
    else:
        cur[1] = max(cur[1], e)
wins.append(tuple(cur))
t0, t1 = max(wins, key=lambda w: w[1] - w[0])
print("decode window %.2f s" % ((t1 - t0) / 1e9))

h2d = [(s, e, b) for s, e, b, ck in ms if ck == 1 and e > t0 and s < t1]
d2h = [(s, e, b) for s, e, b, ck in ms if ck == 2 and e > t0 and s < t1]
d2d = [(s, e, b) for s, e, b, ck in ms if ck == 3 and e > t0 and s < t1]
print("H2D %d copies %.2f GB, D2H %d %.2f GB, D2D %d %.2f GB" % (
    len(h2d), sum(b for _, _, b in h2d) / 1e9, len(d2h), sum(b for _, _, b in d2h) / 1e9,
    len(d2d), sum(b for _, _, b in d2d) / 1e9))

# size histogram of H2D copies
hist = defaultdict(lambda: [0, 0])
for s, e, b in h2d:
    if b < 4096: k = '<4KB'
    elif b < 65536: k = '4-64KB'
    elif b < 1048576: k = '64KB-1MB'
    elif b < 8388608: k = '1-8MB'
    elif b < 67108864: k = '8-64MB'
    else: k = '64MB+'
    hist[k][0] += 1
    hist[k][1] += b
for k in ['<4KB', '4-64KB', '64KB-1MB', '1-8MB', '8-64MB', '64MB+']:
    n, b = hist[k]
    print("H2D %-9s: %6d copies, %.2f GB" % (k, n, b / 1e9))

# achieved bandwidth of the big H2D copies (>=1MB), merged timeline
big = [(s, e, b) for s, e, b in h2d if b >= 1048576]
big.sort()
tot_b = sum(b for _, _, b in big)
tot_t = sum(e - s for s, e, _ in big)
print("H2D copies >=1MB: %d, %.2f GB in %.2f s -> %.1f GB/s" % (len(big), tot_b / 1e9, tot_t / 1e9, tot_b / 1e9 / (tot_t / 1e9)))

# overlap: H2D time with a kernel running vs alone
def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


K = merge([(s, e) for s, e in ks if e > t0 and s < t1])
H = merge([(s, e) for s, e, _ in h2d])
i = j = ov = alone = 0
while i < len(K) and j < len(H):
    s, e = max(K[i][0], H[j][0]), min(K[i][1], H[j][1])
    if e > s:
        ov += e - s
    if K[i][1] < H[j][1]:
        i += 1
    else:
        j += 1
alone = sum(e - s for s, e in H) - ov
print("H2D time overlapping kernels %.2f s, H2D alone (no kernel) %.2f s" % (ov / 1e9, alone / 1e9))
