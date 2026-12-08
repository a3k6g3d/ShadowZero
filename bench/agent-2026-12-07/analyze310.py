import sqlite3, sys

db = sqlite3.connect(r'J:\ShadowZero\bench\nsys-copy310.sqlite')

# copyKind 1 = HtoD (CUPTI_ACTIVITY_MEMCPY_KIND_HTOD)
rows = db.execute(
    'SELECT start, end, bytes, streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY '
    'WHERE copyKind=1 ORDER BY start').fetchall()
t0 = rows[0][0]
print(f'H2D copies: {len(rows)} total span {(rows[-1][1]-t0)/1e9:.1f} s')

kern = db.execute(
    'SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start').fetchall()

def overlap_frac(copies):
    """fraction of the copies' busy time during which a kernel also runs, and idle gaps"""
    # merge kernel intervals into a sorted non-overlapping list
    ks = []
    for s, e in kern:
        if ks and s <= ks[-1][1]:
            if e > ks[-1][1]: ks[-1][1] = e
        else:
            ks.append([s, e])
    ki = 0
    ov = 0.0
    busy = 0.0
    for s, e in copies:
        busy += e - s
        j = ki
        while j < len(ks) and ks[j][1] <= s: j += 1
        x = s
        while j < len(ks) and ks[j][0] < e:
            a = max(x, ks[j][0]); b = min(e, ks[j][1])
            if b > a: ov += b - a
            x = b; j += 1
        ki = j
    return busy, ov

# the >100 MB copies are not necessarily load: report them individually (size, duration, rate)
big = [r for r in rows if r[2] > 100*1024*1024]
print(f'copies >100MB: {len(big)} {sum(r[2] for r in big)/1e9:.1f} GB')
for s, e, b, st in big[:12]:
    print(f'  t+{(s-t0)/1e9:6.2f} s {(e-s)/1e6:8.1f} ms {b/1e6:9.1f} MB -> {b/(e-s)*1e9/1e9:5.1f} GB/s stream {st}')
print('  ...' if len(big) > 12 else '')

prompt = [r for r in rows if r[2] <= 100*1024*1024]
print(f'<=100MB copies: {len(prompt)} {sum(r[2] for r in prompt)/1e9:.2f} GB')

# rate distribution of post-load copies
rates = {}
for s, e, b, st in prompt:
    dur = e - s
    if dur <= 0: continue
    gbs = b / dur * 1e9 / 1e9
    bucket = ('<5', '5-10', '10-15', '15-20', '20-25', '25+')[min(5, int(gbs/5))]
    rates.setdefault(bucket, [0, 0])
    rates[bucket][0] += 1
    rates[bucket][1] += b
print('rate buckets (GB/s): count, GB')
for k in ('<5','5-10','10-15','15-20','20-25','25+'):
    if k in rates: print(f'  {k}: {rates[k][0]:5d} copies {rates[k][1]/1e9:7.2f} GB')

busy, ov = overlap_frac([(s, e) for s, e, b, st in prompt])
print(f'post-load H2D busy {busy/1e9:.2f} s, overlapped with kernels {ov/1e9:.2f} s ({100*ov/busy:.1f}%)')

# size histogram of post-load copies
sizes = {}
for s, e, b, st in prompt:
    mb = round(b/1024/1024, 2)
    key = '1.41 MiB slot' if 1.3 < mb < 1.5 else ('>=10MB' if mb >= 10 else f'{mb:.2f}')
    sizes[key] = sizes.get(key, 0) + 1
top = sorted(sizes.items(), key=lambda kv: -kv[1])[:12]
print('top copy sizes:', top)

# streams
streams = {}
for s, e, b, st in prompt: streams[st] = streams.get(st, 0) + 1
print('streams:', streams)

# per-second rate over the run window (is the copy engine idle between layers?)
import collections
per = collections.Counter()
for s, e, b, st in prompt:
    per[(s - t0)//10**9] += b
print('GB/s by second since trace start (first 80):')
for i in range(80):
    if i in per: print(f'  t+{i}: {per[i]/1e9:6.2f}')
