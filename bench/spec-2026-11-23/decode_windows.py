import sqlite3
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
acts = sorted([(s, e) for s, e in K] + [(s, e) for s, e in C])

# windows split by inactivity > 2 s (linear, single pass)
windows = []
cur = [acts[0][0], acts[0][1]]
for s, e in acts[1:]:
    if s - cur[1] > 2e9:
        windows.append(tuple(cur))
        cur = [s, e]
    else:
        cur[1] = max(cur[1], e)
windows.append(tuple(cur))


def busy(iv, t0, t1):
    # clip and sum a merged list of intervals to a window, linear
    tot = 0
    for s, e in iv:
        if e <= t0:
            continue
        if s >= t1:
            break
        tot += min(e, t1) - max(s, t0)
    return tot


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


tot = defaultdict(int)
big = []
for t0, t1 in windows:
    nb = sum(1 for s, e in acts if s >= t0 and e <= t1)
    if nb < 2000:
        continue
    kw = busy(K, t0, t1)
    cw = busy(C, t0, t1)
    both = inter(K, C)  # whole-capture overlap is small; approximate per window via clipped below
    big.append((t0, t1, t1 - t0, kw, cw, nb))
    tot['T'] += t1 - t0
    tot['kw'] += kw
    tot['cw'] += cw
    tot['nb'] += nb
print("dense windows (>2000 activities): %d, span %.2f s: kernel busy %.1f%%, H2D busy %.1f%%, at least %.1f%% busy, at most %.1f%% idle; %d activities"
      % (len(big), tot['T'] / 1e9, 100 * tot['kw'] / tot['T'], 100 * tot['cw'] / tot['T'],
         100 * max(tot['kw'], tot['cw']) / tot['T'], 100 * (1 - (tot['kw'] + tot['cw']) / tot['T']), tot['nb']))
print("--- the dense windows (a request's prompt+decode) ---")
for t0, t1, T, kw, cw, nb in big:
    print("window %.2f s: kernel %.1f%%, H2D %.1f%%, %d activities" % (T / 1e9, 100 * kw / T, 100 * cw / T, nb))
