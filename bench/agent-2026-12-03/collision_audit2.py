"""PLE collision audit v2 — TRUE aliasing (distinct contexts sharing a row).

v1 counted every draw landing on an occupied slot, so Zipf *repeats* of the
same frequent pair were counted as collisions. The quality-relevant number is
aliasing: how many DISTINCT n-gram contexts map to the same embedding row
(two different contexts forced to share one embedding). This dedupes first.

forward.rs ple_rows() (1395-1422), real tensors from read_ple_tensors.py:
  MULT   = [23703573157769, 20109073645365, 8052911324071]
  PRIME_VOCAB = first 16 primes >= 20,000,000  (the real moduli)
  ROUND_VOCAB = [20,000,000]*16                (the straw-man, div by 128)
"""
import random, bisect, math

MASK = (1 << 64) - 1
MULT = [23703573157769, 20109073645365, 8052911324071]
PRIME_VOCAB = [20000003, 20000023, 20000033, 20000047, 20000059, 20000063,
               20000069, 20000077, 20000081, 20000093, 20000107, 20000147,
               20000153, 20000159, 20000161, 20000171]
ROUND_VOCAB = [20000000] * 16

def mixed_hash(t0, t1, t2, order):
    hist = [t0, t1, t2]
    mixed = (hist[0] * MULT[0]) & MASK
    for s in range(1, order):
        mixed ^= (hist[s] * MULT[s]) & MASK
    return mixed

def main():
    rng = random.Random(0xC0FFEE)
    VOC = 151_936
    alpha = 1.05
    weights = [1.0 / (k + 1) ** alpha for k in range(VOC)]
    cdf, acc = [], 0.0
    for w in weights:
        acc += w; cdf.append(acc)
    def draw():
        return bisect.bisect_left(cdf, rng.random() * acc)

    # Build a large pool of draws, then DEDUPE to the distinct-context set.
    # That set models the genuinely different contexts that occur in text.
    N_DRAWS = 2_000_000
    print(f"== drawing {N_DRAWS} trigrams (Zipf alpha={alpha}, vocab {VOC}) ==")
    tri = set()
    bi = set()
    for _ in range(N_DRAWS):
        t2, t1, t0 = draw(), draw(), draw()
        tri.add((t0, t1, t2)); bi.add((t0, t1))
    print(f"  distinct 2-grams {len(bi):,}  distinct 3-grams {len(tri):,} "
          f"(from {N_DRAWS:,} draws)")

    print("\n== TRUE aliasing (distinct contexts -> same row), per order ==")
    for label, vocabs in (("PRIME (real)", PRIME_VOCAB),
                          ("ROUND 20M (straw-man)", ROUND_VOCAB)):
        for order, ctxset in ((2, bi), (3, tri)):
            # per-head: slot -> count of DISTINCT contexts landing there
            occ = [dict() for _ in range(8)]
            if order == 2:
                for (t0, t1) in ctxset:
                    m = mixed_hash(t0, t1, 0, 2)
                    for j in range(8):
                        i = j  # (order-2)*8 + j
                        occ[j][m % vocabs[i]] = occ[j].get(m % vocabs[i], 0) + 1
            else:
                for (t0, t1, t2) in ctxset:
                    m = mixed_hash(t0, t1, t2, 3)
                    for j in range(8):
                        i = 8 + j
                        occ[j][m % vocabs[i]] = occ[j].get(m % vocabs[i], 0) + 1
            for j in range(8):
                d = occ[j]
                n_ctx = sum(d.values())          # distinct contexts (this head)
                n_rows = len(d)                  # rows they occupy
                aliased = n_ctx - n_rows         # extra contexts forced to share
                # rows holding >1 distinct context
                multi = sum(1 for v in d.values() if v > 1)
                print(f"  {label:24s} order {order} head {j}: "
                      f"{n_ctx:,} distinct ctx -> {n_rows:,} rows, "
                      f"aliased {aliased:,} ({100*aliased/n_ctx:5.2f}%), "
                      f"{multi:,} rows hold >1 ctx")

if __name__ == "__main__":
    main()
