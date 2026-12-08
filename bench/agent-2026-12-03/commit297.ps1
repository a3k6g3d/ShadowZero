# STATUS 297 commit (collision audit CLOSED + tools/rebuild_restart.ps1). No pathspec; own hunks only.
Set-Location J:\ShadowZero
$msg = "STATUS 297: PLE n-gram hash collision audit CLOSED - the moduli are ALREADY 16 distinct primes (first 16 primes >= 20,000,000, verified; multipliers all odd, mult0 prime), so the Engram prime-modulus lever is already implemented by the model author. CPU-only sim of forward.rs ple_rows() over Zipf draws: per-head aliasing ~2.74% (order 2) / ~4.36% (order 3) = ideal-uniform birthday bound (prime == round per head); the real win of DISTINCT primes is cross-head independence - full aliasing (pair collides in all 8 heads) 0.0000% real-primes vs 0.4941%/0.7152% shared-round; low-bit bias P(1)=0.495-0.503 unbiased. No collision lever left. Also commits tools/rebuild_restart.ps1 (mine, DryRun-tested)."
cmd /c "git commit -m ""$msg"""
if ($LASTEXITCODE -ne 0) { "COMMIT FAILED"; exit 1 }
"--- HEAD ---"
git log -1 --oneline
"--- index clean? ---"
git diff --cached --name-only
"(empty above = clean)"
git status --porcelain | Select-String -Pattern 'rebuild_restart|STATUS'
