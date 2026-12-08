# STATUS 315 step 3: srcKind truth + per-prompt windows for the copy310 trace.
import sqlite3, collections

db = sqlite3.connect(r'J:\ShadowZero\bench\nsys-copy310.sqlite')
t0 = db.execute('SELECT MIN(start) FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]

# srcKind histogram over all H2D copies
h = db.execute('SELECT srcKind, COUNT(*), SUM(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY '
               'WHERE copyKind=1 GROUP BY srcKind').fetchall()
print('H2D srcKind (kind, count, GB):', [(k, n, round(b/1e9, 2)) for k, n, b in h])

# what are the copies at t+43-46 (the cold burst)? size + stream + srcKind
rows = db.execute('SELECT start, end, bytes, streamId, srcKind FROM CUPTI_ACTIVITY_KIND_MEMCPY '
                  'WHERE copyKind=1 ORDER BY start').fetchall()
burst = [r for r in rows if t0 + 43e9 <= r[0] < t0 + 47e9]
print(f't+43..47 burst: {len(burst)} copies {sum(r[2] for r in burst)/1e9:.2f} GB')
big = sorted(burst, key=lambda r: -r[2])[:8]
for s, e, b, st, sk in big:
    print(f'  t+{(s-t0)/1e9:5.2f} {(e-s)/1e6:7.1f} ms {b/1e6:8.1f} MB {b/(e-s)*1e3/1e6:5.1f} GB/s str{st} src{sk}')

# kernel idle gaps > 0.15 s after t+13 (prompt boundaries)
kern = db.execute('SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start').fetchall()
ks = []
for s, e in kern:
    if ks and s <= ks[-1][1]:
        if e > ks[-1][1]: ks[-1][1] = e
    else:
        ks.append([s, e])
prev = t0 + 13e9
print('kernel-busy segments after t+13 (merged, >0.5 s long):')
segs = []
for a, b in ks:
    if b < t0 + 13e9: continue
    if a - prev > 1.5e8 and segs:
        pass
    segs.append((a, b))
    prev = b
# merge with gap > 0.15s
merged = []
for a, b in segs:
    if merged and a - merged[-1][1] < 1.5e8:
        merged[-1][1] = max(merged[-1][1], b)
    else:
        merged.append([a, b])
for a, b in merged:
    if b - a > 5e8:
        # copies inside
        gb = sum(by for s, e, by, st, sk in rows if (s + e) / 2 >= a and (s + e) / 2 < b)
        pg = sum(by for s, e, by, st, sk in rows if (s + e) / 2 >= a and (s + e) / 2 < b and sk == 1)
        nk = sum(1 for s, e in kern if (s + e) / 2 >= a and (s + e) / 2 < b)
        print(f'  t+{(a-t0)/1e9:6.2f}..{(b-t0)/1e9:6.2f} ({(b-a)/1e9:4.1f} s) '
              f'H2D {gb/1e9:6.2f} GB ({pg/1e9:5.2f} pageable) kernels {nk}')
