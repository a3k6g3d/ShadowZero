"""STATUS 312: what a RAM pinned tier buys offline - pin the placement's top-N experts per layer
and replay a routing log (tools/cache_sim.py policies, same access rules).

    python bench/agent-2026-12-08/cache_sim312.py ROUTE_LOG CACHE_DUMP PRIOR [--skip N] [--frac F]

PRIOR is J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18/layer_placements.bin
(16-B header + 512 u16 per layer, expert ids in placement order).  The dump's pinned list is
empty in these captures (--ram-tier-gib 0), so the prior comes from the file.  For each frac
the tier holds round(frac * slots) experts per layer, the top of the prior; the rest of the
slots are LRU.  Prints hits per frac next to today's (all-slots LRU) number.
"""
import struct
import sys
from collections import OrderedDict


def load_log(path):
    b = open(path, 'rb').read()
    n = struct.unpack_from('<I', b, 0)[0]
    at = 4 + 4 * n
    k = struct.unpack_from('<I', b, at)[0]
    at += 4
    rec = (k + 1) * 2
    recs = [struct.unpack_from('<%dH' % (k + 1), b, at + i * rec) for i in range((len(b) - at) // rec)]
    layers = max(r[0] for r in recs) + 1
    toks = [recs[i:i + layers] for i in range(0, len(recs) // layers * layers, layers)]
    return toks, layers


def load_dump(path):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) < 3:
            continue
        out[int(p[0])] = (int(p[1]), int(p[2]), [int(x) for x in p[3].split(',')] if len(p) > 3 and p[3] else [])
    return out


def load_prior(path, layers):
    # SHRC v1: magic, u32 version, u32 n_layer, u32 n_expert, u64 tokens, then u64 count[n_layer][n_expert] LE
    b = open(path, 'rb').read()
    magic, ver, n_layer, n_expert = struct.unpack_from('<4sIII', b, 0)
    assert magic == b'SHRC' and ver == 1, (magic, ver)
    assert n_layer == layers, (n_layer, layers)
    out = []
    for l in range(n_layer):
        cnt = struct.unpack_from('<%dQ' % n_expert, b, 24 + 8 * n_expert * l)
        out.append(sorted(range(n_expert), key=lambda e: (-cnt[e], e)))
    return out


class PinnedLru:
    def __init__(self, slots, pin):
        self.pin = set(pin)
        self.cap = slots - len(self.pin)
        self.lru = OrderedDict()

    def access(self, experts):
        hits = 0
        for e in experts:
            if e in self.pin:
                hits += 1
            elif e in self.lru:
                hits += 1
                self.lru.move_to_end(e)
        for e in experts:
            if e in self.pin or e in self.lru:
                self.lru.move_to_end(e) if e in self.lru else None
                continue
            while len(self.lru) >= self.cap:
                try:
                    victim = next(x for x in self.lru if x not in experts)
                except StopIteration:
                    break  # no evictable victim: the miss is served transiently, as the engine copies it for this token
                del self.lru[victim]
            if len(self.lru) < self.cap:
                self.lru[e] = True
        return hits


def run(toks, layers, dump, prior, n_pin, skip):
    hits = total = 0
    sims = {}
    for l in range(layers):
        if l not in dump:
            continue
        slots = dump[l][0]
        pin = prior[l][:min(n_pin(l, slots), slots)]
        sims[l] = PinnedLru(slots, pin)
    for t, tok in enumerate(toks):
        for l in range(layers):
            if l not in sims:
                continue
            ex = list(tok[l][1:])
            h = sims[l].access(ex)
            if t >= skip:
                hits += h
                total += len(ex)
    return hits / max(total, 1)


def main():
    toks, layers = load_log(sys.argv[1])
    dump = load_dump(sys.argv[2])
    prior = load_prior(sys.argv[3], layers)
    skip = int(sys.argv[sys.argv.index('--skip') + 1]) if '--skip' in sys.argv else 0
    slots_tot = sum(d[0] for d in dump.values())
    print(f"{len(toks)} tokens ({skip} not counted), {layers} layers, {slots_tot} slots")
    print("gib = experts x 1.41 MiB (the measured expert weight size)")
    for name, n_pin in (
        ("today: 0 pinned (all LRU)", lambda s, sl: 0),
        ("tier 8 GiB  (frac 0.12)", lambda s, sl: round(0.12 * sl)),
        ("tier 16 GiB (frac 0.25)", lambda s, sl: round(0.25 * sl)),
        ("tier 32 GiB (frac 0.50)", lambda s, sl: round(0.50 * sl)),
        ("tier 64 GiB (frac 1.00)", lambda s, sl: sl),
    ):
        n = sum(n_pin(0, dump[l][0]) for l in dump)
        gib = n * 1.41 * (1 << 20) / (1 << 30)
        r = run(toks, layers, dump, prior, n_pin, skip)
        print(f"{name:26s} {n:6d} pinned {gib:6.1f} GiB {100 * r:5.1f}% hits")


if __name__ == '__main__':
    main()
