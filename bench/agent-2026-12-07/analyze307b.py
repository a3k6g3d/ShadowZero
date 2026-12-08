import re, statistics

def med(xs):
    xs = sorted(xs)
    return xs[len(xs)//2]

for i in range(4):
    p = rf"J:\ShadowZero\target\bench\hostdelay307-srv{i}.txt.err"
    waits, hosts, fetches, sums = [], [], [], []
    for ln in open(p, encoding="utf-8", errors="replace"):
        if not ln.startswith("vtime:"):
            continue
        m = re.search(r"wait for the router (\d+); host (\d+) = .*?fetch copies ([\d.]+)", ln)
        if m:
            w, h, f = int(m.group(1)), int(m.group(2)), float(m.group(3))
            waits.append(w); hosts.append(h); fetches.append(f); sums.append(w + h)
    arm = "A (delay 0)" if i in (0, 3) else "B (delay 150)"
    print(f"srv{i} arm {arm}: {len(sums)} vtime lines")
    print(f"  all medians: wait {med(waits)} host {med(hosts)} wait+host {med(sums)} fetch {med(fetches):.1f}")
    print(f"  first 20 medians: wait {med(waits[:20])} host {med(hosts[:20])} sum {med(sums[:20])}")
    print(f"  last 20 medians:  wait {med(waits[-20:])} host {med(hosts[-20:])} sum {med(sums[-20:])}")
    print(f"  host min/med/max: {min(hosts)}/{med(hosts)}/{max(hosts)}   sum min/med/max: {min(sums)}/{med(sums)}/{max(sums)}")
