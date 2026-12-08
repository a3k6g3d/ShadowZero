import sqlite3, collections, bisect

FULL = r'J:\ShadowZero\target\bench\nsys-copy310-full.sqlite'
db = sqlite3.connect(FULL)

def table(name):
    try:
        return db.execute(f'SELECT count(*) FROM {name}').fetchone()[0]
    except sqlite3.Error as e:
        return f'MISSING ({e})'

for t in ('CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER',
          'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION', 'CUPTI_ACTIVITY_KIND_MEMCPY',
          'CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_MEMSET',
          'StringIds', 'NVTX_EVENTS'):
    print(t, table(t))

# resolve kernel names via StringIds (demangledName or shortName)
try:
    names = dict(db.execute('SELECT id, value FROM StringIds').fetchall())
except sqlite3.Error:
    names = {}

kern = db.execute('SELECT start, end, COALESCE(demangledName, shortName) FROM '
                  'CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start').fetchall()
print(f'kernels: {len(kern)}')

t0 = kern[0][0]
# prompt windows from analyze315c (ns relative to this trace's first kernel)
# p1 busy 40.17..46.72 + 46.93..48.19 ; p2 49.66..55.94 + 56.16..56.86 ; p3 58.56..64.93 + rest
W = {'p1': (40.17, 48.19), 'p2': (49.66, 56.86), 'p3': (58.56, 66.5)}

def in_win(t_ns):
    s = (t_ns - t0) / 1e9
    for k, (a, b) in W.items():
        if a <= s <= b:
            return k
    return None

# per-window kernel-name totals (top by total GPU time)
for w in W:
    agg = collections.Counter(); cnt = collections.Counter()
    for s, e, nm in kern:
        if in_win(s) == w:
            nmv = names.get(nm, str(nm))
            agg[nmv] += e - s
            cnt[nmv] += 1
    print(f'\n== {w}: top kernels by GPU time ==')
    for nm, tot in agg.most_common(12):
        print(f'  {tot/1e6:8.1f} ms {cnt[nm]:6d}x {nm[:110]}')

# gaps between kernels within each window (GPU idle inside a prompt)
ks = [(s, e) for s, e, _ in kern]
for w, (a, b) in W.items():
    seg = [(s, e) for s, e in ks if a <= (s - t0)/1e9 <= b]
    gaps = []
    for i in range(1, len(seg)):
        g = seg[i][0] - seg[i-1][1]
        if g > 2e6:  # >2 ms GPU gap inside the prompt
            gaps.append((seg[i-1][1], g))
    tot = sum(g for _, g in gaps)
    print(f'\n== {w}: GPU gaps >2 ms inside window: {len(gaps)} total {tot/1e6:.0f} ms ==')
    for st, g in sorted(gaps, key=lambda x: -x[1])[:8]:
        print(f'  t+{(st-t0)/1e9:6.2f} gap {g/1e6:7.1f} ms')

# RUNTIME records during the largest gaps: what is the host doing?
try:
    rt = db.execute('SELECT start, end, cbid, COALESCE(correlationId,0) FROM '
                    'CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start').fetchall()
except sqlite3.Error as e:
    rt = []
    print('RUNTIME missing:', e)
print(f'\nRUNTIME records: {len(rt)}')

# biggest gaps -> classify host API calls in each gap
big = []
for w, (a, b) in W.items():
    seg = [(s, e) for s, e in ks if a <= (s - t0)/1e9 <= b]
    for i in range(1, len(seg)):
        g = seg[i][0] - seg[i-1][1]
        if g > 100e6:  # >100 ms
            big.append((w, seg[i-1][1], seg[i][0], g))
big.sort(key=lambda x: -x[3])
# cbid -> name via StringIds? CUPTI cbid names are numeric; just count cbid per gap
for w, gs, ge, g in big[:10]:
    calls = [r for r in rt if gs <= r[0] <= ge]
    cb = collections.Counter(r[2] for r in calls)
    print(f'gap {w} t+{(gs-t0)/1e9:.2f} {g/1e6:.0f} ms: {len(calls)} runtime calls, top cbids {cb.most_common(6)}')
    # longest single call in the gap
    if calls:
        longest = max(calls, key=lambda r: r[1]-r[0])
        print(f'   longest call cbid {longest[2]} {(longest[1]-longest[0])/1e6:.1f} ms')
