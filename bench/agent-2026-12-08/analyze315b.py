# STATUS 315 step 2: map the copy310 trace windows to prompts by kernel names.
import sqlite3, collections

db = sqlite3.connect(r'J:\ShadowZero\bench\nsys-copy310.sqlite')
t0 = db.execute('SELECT MIN(start) FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]

# kernels with names
rows = db.execute(
    'SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k '
    'JOIN String s ON k.demangledNameId = s.id ORDER BY k.start').fetchall()
print(f'{len(rows)} named kernel records')

# per-second: top kernel name share + H2D GB (pageable)
h2d = db.execute('SELECT start, end, bytes, srcKind FROM CUPTI_ACTIVITY_KIND_MEMCPY '
                 'WHERE copyKind=1 ORDER BY start').fetchall()

last = -1
for sec in range(0, 79):
    s = t0 + sec * 1e9; e = s + 1e9
    names = collections.Counter(); busy = 0
    for a, b, n in rows:
        if b <= s or a >= e: continue
        names[n] += min(b, e) - max(a, s); busy += min(b, e) - max(a, s)
    gb = sum(min(b, e) - max(a, s) for a, b, by, sk in h2d if b > s and a < e
             for _ in [0])  # crude: full bytes if copy touches this second
    if not names:
        print(f'{sec:3d} idle')
        continue
    top = names.most_common(3)
    print(f'{sec:3d} kern {100*busy/1e9:5.1f}% H2D {gb/1e9:5.2f} GB | ' +
          ' | '.join(f'{n.split("(")[0][:40]} {100*v/busy:4.1f}%' for n, v in top))
