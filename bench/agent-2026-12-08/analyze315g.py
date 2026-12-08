import sqlite3, collections

db = sqlite3.connect(r'J:\ShadowZero\target\bench\nsys-copy310-full.sqlite')
names = dict(db.execute('SELECT id, value FROM StringIds').fetchall())
kern = db.execute('SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start').fetchall()
t0 = kern[0][0]

# prompt 1 pre-window: request arrives ~t+32.9 (client wall 15.3 s ending at
# last kernel t+48.19), first kernel t+40.17 -> attribute t+32.9..40.17.
A, B = 32.9e9 + t0, 40.17e9 + t0

rt = db.execute('SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME '
                'WHERE start >= ? AND start <= ? ORDER BY (end-start) DESC',
                (A, B)).fetchall()
agg = collections.Counter(); cnt = collections.Counter()
for s, e, nm in rt:
    nmv = names.get(nm, str(nm))
    agg[nmv] += e - s
    cnt[nmv] += 1
tot = sum(agg.values())
print(f'pre-window runtime calls: {len(rt)} total busy {tot/1e6:.0f} ms over 7.27 s')
for nm, ms in agg.most_common(15):
    print(f'  {ms/1e6:8.1f} ms {cnt[nm]:6d}x {nm[:90]}')

# longest individual calls
print('longest single calls:')
for s, e, nm in rt[:12]:
    print(f'  t+{(s-t0)/1e9:6.2f} {(e-s)/1e6:8.1f} ms {names.get(nm, str(nm))[:80]}')

# GPU activity in the pre-window (kernels/memcpy)
kp = [(s, e) for s, e in kern if A <= s <= B]
busy = sum(e - s for s, e in kp)
print(f'kernels in pre-window: {len(kp)} busy {busy/1e6:.1f} ms')
mc = db.execute('SELECT start, end, bytes, copyKind, srcKind FROM CUPTI_ACTIVITY_KIND_MEMCPY '
                'WHERE start >= ? AND start <= ?', (A, B)).fetchall()
print(f'memcpy in pre-window: {len(mc)} {sum(r[2] for r in mc)/1e9:.2f} GB')
kinds = collections.Counter((r[3], r[4]) for r in mc)
print('  kinds (copyKind,srcKind):', dict(kinds))
for s, e, b, ck, sk in sorted(mc, key=lambda r: -r[2])[:10]:
    print(f'  t+{(s-t0)/1e9:6.2f} {(e-s)/1e6:7.1f} ms {b/1e6:8.1f} MB kind {ck} src {sk}')

# same for warm prompts' pre-windows for comparison (p2: wall 8.4 s ending
# last kernel t+56.86 -> arrives ~t+48.5, first kernel t+49.66)
A2, B2 = 48.5e9 + t0, 49.66e9 + t0
rt2 = db.execute('SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME '
                 'WHERE start >= ? AND start <= ?', (A2, B2)).fetchall()
agg2 = collections.Counter()
for s, e, nm in rt2:
    agg2[names.get(nm, str(nm))] += e - s
print(f'\nwarm p2 pre-window (1.16 s): {len(rt2)} calls {sum(agg2.values())/1e6:.0f} ms busy')
for nm, ms in agg2.most_common(8):
    print(f'  {ms/1e6:8.1f} ms {nm[:90]}')
