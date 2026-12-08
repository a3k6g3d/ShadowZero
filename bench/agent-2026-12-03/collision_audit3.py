"""PLE collision audit v3 — the REAL prime-vs-round difference.

v2 measured per-head aliasing and found prime ~= round (both ~ideal birthday).
That missed the actual point: the 8 heads of one order share the SAME `mixed`
value. With a ROUND modulus (all heads = 20,000,000) the slot `mixed % 20M` is
IDENTICAL across all 8 heads, so two distinct contexts that collide in one head
collide in EVERY head -> that context pair is indistinguishable across the whole
PLE layer (full aliasing, catastrophic for that pair). With DISTINCT PRIME
moduli (the real config) a collision in head 0 is independent of head 1..7, so a
colliding pair shares only ONE head's embedding (mild). That is why the author
chose distinct primes.

Metric: of all distinct-context PAIRS, how many collide in ALL heads at once
(full aliasing) vs in EXACTLY ONE head (mild)? Compare PRIME vs ROUND.
"""
import random, bisect, itertools, math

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

    # Build a SMALLER distinct-context set so the full pair scan is feasible.
    # Full aliasing rate ~ (n/S)^8-ish for prime, ~ n/S for round-shared, so a
    # modest n still shows the qualitative gap.
    N_DRAWS = 300_000
    tri, bi = {}, {}
    for _ in range(N_DRAWS):
        t2, t1, t0 = draw(), draw(), draw()
        tri[(t0, t1, t2)] = mixed_hash(t0, t1, t2, 3)
        bi[(t0, t1)] = mixed_hash(t0, t1, 0, 2)
    print(f"distinct 2-grams {len(bi):,}  distinct 3-grams {len(tri):,}")

    # For order 3: bucket contexts by their slot in EACH head, then count
    # pairs that appear in the same bucket of ALL 8 heads (full aliasing).
    for label, vocabs in (("PRIME (real)", PRIME_VOCAB),
                          ("ROUND 20M (straw-man)", ROUND_VOCAB)):
        for order, ctx in ((2, bi), (3, tri)):
            base = (order - 2) * 8
            # full-aliasing signature: the tuple of 8 slots. Two contexts with
            # the SAME signature collide in all 8 heads = full aliasing.
            sig = {}
            for c, m in ctx.items():
                key = tuple(m % vocabs[base + j] for j in range(8))
                sig[key] = sig.get(key, 0) + 1
            n_ctx = sum(sig.values())
            n_sig = len(sig)
            full = n_ctx - n_sig   # extra contexts sharing a full signature
            # also: how many heads does a typical colliding pair share?
            # build per-head collision counts for the most-collided context
            print(f"\n{label} order {order}: {n_ctx:,} distinct contexts -> "
                  f"{n_sig:,} distinct 8-head signatures; "
                  f"FULL aliasing (collide in all 8 heads) {full:,} "
                  f"({100*full/n_ctx:.4f}%)")

if __name__ == "__main__":
    main()
