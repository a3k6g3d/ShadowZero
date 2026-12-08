"""PLE n-gram hash collision audit (CPU-only, no GPU park).

Replicates forward.rs ple_rows() (lines 1395-1422):
  hist(s) = tokens[n-1-s] else ple_eos if past last_eos
  for order 2..=3:
    mixed = hist(0) * mult[0]
    for s in 1..order: mixed ^= hist(s) * mult[s]   (wrapping u64)
    for j in 0..8: i = (order-2)*8 + j
      row = mixed.rem_euclid(vocab[i]) + offsets[i]

Real tensors (read_ple_tensors.py, ngram_embedding.safetensors):
  mult   = [23703573157769, 20109073645365, 8052911324071]  (all ODD)
  vocab  = first 16 primes >= 20,000,000  (PRIME moduli, Engram-style)
  offsets = cumulative sums

Audit:
  A) primality/2^k factor check of moduli + multipliers
  B) empirical collision rate over Zipf-sampled token triples,
     current PRIME moduli vs round 20,000,000 (the "divisible by 128"
     straw-man) -- does primality actually reduce collisions for this
     XOR-of-odd-products hash?
  C) low-bit structure check: is mixed's low bits biased (the failure
     mode prime moduli are supposed to fix)?
"""
import random, struct, sys
from fractions import Fraction

MASK = (1 << 64) - 1
MULT = [23703573157769, 20109073645365, 8052911324071]
PRIME_VOCAB = [20000003, 20000023, 20000033, 20000047, 20000059, 20000063,
               20000069, 20000077, 20000081, 20000093, 20000107, 20000147,
               20000153, 20000159, 20000161, 20000171]
ROUND_VOCAB = [20000000] * 16   # the straw-man (divisible by 128)

def is_prime(n):
    if n < 2: return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0: return n == p
    # Miller-Rabin deterministic for < 3.3e24 with these bases
    d, r = n - 1, 0
    while d % 2 == 0: d //= 2; r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1): continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1: break
        else: return False
    return True

def mixed_hash(t0, t1, t2, order):
    """order 2 uses t0,t1; order 3 uses t0,t1,t2 (hist(0)=t0 = newest)."""
    hist = [t0, t1, t2]
    mixed = (hist[0] * MULT[0]) & MASK
    for s in range(1, order):
        mixed ^= (hist[s] * MULT[s]) & MASK
    return mixed

def zipf_tokens(n, vocab_size, rng, alpha=1.08):
    """Zipf-distributed token ids (realistic LLM token frequency)."""
    # precompute CDF once outside; here linear scan is fine for demo size
    return None

def main():
    rng = random.Random(0xC0FFEE)
    # ---- A) factor / primality check
    print("== A) modulus + multiplier structure ==")
    for i, v in enumerate(PRIME_VOCAB):
        print(f"  head {i:2d} prime_vocab {v:11d} prime={is_prime(v)} "
              f"mod128={v % 128} mod2={v % 2}")
    for i, m in enumerate(MULT):
        print(f"  mult {i} {m:20d} odd={m % 2} "
              f"factors-of-2={((m & -m).bit_length() - 1)} prime={is_prime(m)}")
    print(f"  round straw-man 20,000,000: divisible by 128 = "
          f"{20000000 % 128 == 0}; prime = {is_prime(20000000)}")

    # ---- B) empirical collisions over Zipf triples
    # realistic vocab ~ 151k (Qwen3 tokenizer). Zipf alpha ~1.0-1.1.
    VOC = 151_936
    N = 200_000
    alpha = 1.05
    # build Zipf CDF (harmonic weights) once
    import bisect
    weights = [1.0 / (k + 1) ** alpha for k in range(VOC)]
    cdf, acc = [], 0.0
    for w in weights:
        acc += w; cdf.append(acc)
    def draw():
        return bisect.bisect_left(cdf, rng.random() * acc)
    print(f"\n== B) collision rate, {N} trigram draws, Zipf alpha={alpha}, "
          f"vocab {VOC} ==")
    for label, vocabs in (("PRIME (real)", PRIME_VOCAB),
                          ("ROUND 20M (straw-man)", ROUND_VOCAB)):
        for order in (2, 3):
            # per-head slot occupancy for the 8 heads of this order
            occ = [dict() for _ in range(8)]
            for _ in range(N):
                t2, t1, t0 = draw(), draw(), draw()   # t0 = newest token
                m = mixed_hash(t0, t1, t2, order)
                for j in range(8):
                    i = (order - 2) * 8 + j
                    slot = m % vocabs[i]
                    d = occ[j]
                    d[slot] = d.get(slot, 0) + 1
            tot = sum(sum(d.values()) for d in occ)
            uniq = sum(len(d) for d in occ)
            # collisions = draws that landed on an already-occupied slot
            coll = tot - uniq
            # expected collisions if hash were ideal-uniform over the slot
            # space of each head: n - slots*(1-(1-1/slots)^n)
            import math
            exp = 0.0
            for j in range(8):
                S = vocabs[(order - 2) * 8 + j]
                exp += N - S * (1 - math.exp(-N / S))
            print(f"  {label:24s} order {order}: distinct {uniq:7d}/{tot} "
                  f"collisions {coll:6d} ({100*coll/tot:5.2f}%)  "
                  f"ideal-uniform ~{int(exp):d}")
    # ---- C) low-bit structure of mixed (the bias prime moduli fix)
    print("\n== C) low-bit bias of mixed (order 3) ==")
    for bit in range(8):
        ones = 0
        for _ in range(20_000):
            t2, t1, t0 = draw(), draw(), draw()
            if (mixed_hash(t0, t1, t2, 3) >> bit) & 1: ones += 1
        print(f"  bit {bit}: P(1) = {ones/20000:.4f}")

if __name__ == "__main__":
    main()
