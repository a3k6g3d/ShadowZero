import sqlite3, collections

db = sqlite3.connect(r'J:\ShadowZero\target\bench\nsys-copy310-full.sqlite')
for t in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'):
    print(t, [r[1] for r in db.execute(f'PRAGMA table_info({t})')])

names = dict(db.execute('SELECT id, value FROM StringIds').fetchall())
kern = db.execute('SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start').fetchall()
t0 = kern[0][0]
W = {'p1': (40.17, 48.19), 'p2': (49.66, 56.86), 'p3': (58.56, 66.5)}

rt = db.execute('SELECT start, end, nameId, correlationId FROM '
                'CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start').fetchall()
print('RUNTIME rows', len(rt))

def gaps(w, min_ms):
    a, b = W[w]
    seg = [(s, e) for s, e in kern if a <= (s - t0)/1e9 <= b]
    out = []
    for i in range(1, len(seg)):
        g = seg[i][0] - seg[i-1][1]
        if g > min_ms*1e6:
            out.append((seg[i-1][1], seg[i][0], g))
    return out

for w in W:
    for gs, ge, g in gaps(w, 5):
        calls = [r for r in rt if gs <= r[0] <= ge and r[1] <= ge]
        agg = collections.Counter()
        for r in calls:
            nm = names.get(r[2], str(r[2]))
            agg[nm] += r[1] - r[0]
        top = agg.most_common(4)
        tot = sum(agg.values())
        print(f'{w} gap t+{(gs-t0)/1e9:6.2f} {g/1e6:6.1f} ms: {len(calls)} runtime calls '
              f'{tot/1e6:.1f} ms busy: ' + '; '.join(f'{nm} {ms/1e6:.1f}ms' for nm, ms in top))

# SYNCHRONIZATION during windows: what kind of syncs, per window
try:
    sync = db.execute('SELECT start, end, type FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION').fetchall()
    kinds = collections.Counter()
    for s, e, ty in sync:
        sec = (s - t0)/1e9
        for w, (a, b) in W.items():
            if a <= sec <= b:
                kinds[(w, ty)] += 1
    print('SYNC kinds per window:', dict(kinds))
except sqlite3.Error as ex:
    print('SYNC err', ex)
