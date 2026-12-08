# STATUS 315: offline analysis of bench\nsys-copy310.sqlite - why is prompt 1
# cold at 624.8 tok/s when prompts 2/3 run at 1069.6/1081.4?
# Client walls (from %TEMP%\nsys_copy310.client.txt):
#   p1 9551 tok @624.8 -> 15.3 s wall (24 tok decode @31.0 = 0.77 s, prefill ~14.5 s)
#   p2 9027 @1069.6 -> 8.4 s wall (decode 58.3 -> 0.41 s, prefill ~8.0 s)
#   p3 9270 @1081.4 -> 8.6 s wall (decode 57.8 -> 0.41 s, prefill ~8.2 s)
import sqlite3, collections

db = sqlite3.connect(r'J:\ShadowZero\bench\nsys-copy310.sqlite')
rows = db.execute(
    'SELECT start, end, bytes, streamId, srcKind FROM CUPTI_ACTIVITY_KIND_MEMCPY '
    'WHERE copyKind=1 ORDER BY start').fetchall()
t0 = rows[0][0]
kern = db.execute(
    'SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start').fetchall()

# merge kernel intervals
ks = []
for s, e in kern:
    if ks and s <= ks[-1][1]:
        if e > ks[-1][1]: ks[-1][1] = e
    else:
        ks.append([s, e])

def in_kernel(s, e):
    """kernel-busy ns inside [s,e)"""
    tot = 0
    for a, b in ks:
        if b <= s: continue
        if a >= e: break
        tot += min(b, e) - max(a, s)
    return tot

def copy_stats(s, e):
    """H2D bytes in window split by srcKind, count, busy ns, overlapped-with-kernel ns"""
    gb = collections.Counter(); n = 0; busy = 0
    for a, b, by, st, sk in rows:
        mid = (a + b) / 2
        if s <= mid < e:
            gb[sk] += by; n += 1; busy += b - a
    return gb, n, busy

# srcKind codes: 1 = pageable host, 2 = pinned host (CUPTI memory kinds)
# find model-load end: last >100MB copy
load_end = max(b for a, b, by, st, sk in rows if by > 100*1024*1024)
print(f'load ends t+{(load_end-t0)/1e9:.2f} s; trace ends t+{(max(k[1] for k in ks)-t0)/1e9:.1f} s')

# prompt windows: locate them by kernel gaps after load_end (idle between requests)
gaps = []
for i in range(1, len(ks)):
    g = ks[i][0] - ks[i-1][1]
    if g > 2e8 and ks[i][0] > load_end:  # >0.2 s gap
        gaps.append((ks[i-1][1], ks[i][0], g/1e6))
print('gaps >0.2s after load (ms):', [(f't+{(a-t0)/1e9:.2f}', f'{g:.0f}') for a, b, g in gaps])

# per-second table over the whole trace: kernel busy %, H2D GB, pinned vs pageable
per_k = collections.Counter(); per_gb = collections.Counter(); per_pg = collections.Counter()
for a, b in ks:
    i = int((a - t0) // 1e9); j = int((b - t0) // 1e9)
    for x in range(i, j + 1):
        s = t0 + x * 1e9; e = s + 1e9
        per_k[x] += in_kernel(max(a, s), min(b, e))
for a, b, by, st, sk in rows:
    i = int((a - t0) // 1e9); j = int((b - t0) // 1e9)
    for x in range(i, j + 1):
        frac = 1.0
        if b > a:
            s = t0 + x * 1e9; e = s + 1e9
            frac = (min(b, e) - max(a, s)) / (b - a)
        per_gb[x] += by * frac
        if sk == 1: per_pg[x] += by * frac
print('sec  kern%  H2D GB  of which pageable GB')
for x in range(0, int((max(k[1] for k in ks) - t0) / 1e9) + 1):
    if x in per_k or x in per_gb:
        print(f'{x:4d} {100*per_k[x]/1e9:5.1f} {per_gb[x]/1e9:7.2f} {per_pg[x]/1e9:8.2f}')
