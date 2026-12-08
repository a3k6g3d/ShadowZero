# STATUS 315 step 4: where is prompt 1's extra host time? Long API calls + kernel names.
import sqlite3, collections

db = sqlite3.connect(r'J:\ShadowZero\bench\nsys-copy310.sqlite')
t0 = db.execute('SELECT MIN(start) FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]

for tab in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER'):
    try:
        n = db.execute(f'SELECT COUNT(*) FROM {tab}').fetchone()[0]
    except sqlite3.OperationalError:
        print(f'{tab}: absent'); continue
    print(f'{tab}: {n} records')
    try:
        rows = db.execute(f'''SELECT r.start, r.end, s.value FROM {tab} r
            JOIN String s ON r.nameId = s.id ORDER BY r.end - r.start DESC LIMIT 15''').fetchall()
        for s, e, v in rows[:15]:
            print(f'  t+{(s-t0)/1e9:7.2f} {(e-s)/1e6:9.1f} ms {v[:50]}')
    except sqlite3.OperationalError as ex:
        print('  query fail', ex)

# kernel names per second, seconds 38-79
rows = db.execute(
    'SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k '
    'JOIN String s ON k.demangledNameId = s.id ORDER BY k.start').fetchall()
print('\nsec kern% top-kernel shares (38..79):')
for sec in range(38, 79):
    s = t0 + sec * 1e9; e = s + 1e9
    names = collections.Counter(); busy = 0
    for a, b, n in rows:
        if b <= s or a >= e: continue
        names[n] += min(b, e) - max(a, s); busy += min(b, e) - max(a, s)
    if not names:
        print(f'{sec:3d} idle'); continue
    top = names.most_common(3)
    print(f'{sec:3d} {100*busy/1e9:5.1f}% | ' +
          ' | '.join(f'{n.split("(")[0].replace("void ","")[:36]} {100*v/busy:4.1f}%' for n, v in top))
