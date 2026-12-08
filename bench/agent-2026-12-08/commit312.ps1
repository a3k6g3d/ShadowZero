Set-Location J:\ShadowZero
$msg = 'STATUS 312: RAM-tier residency A/B on the bench server - the pinned RAM tier is worth +15.1 pct decode on the fair pair (A1 tier0 42.6 vs B2 tier16 49.0 tok/s), +46.8 pct against a cold file cache; file wait per step 407->284 ms, half the misses served from RAM; offline sim shows a prior-pinned set inside the VRAM slots shrinks hits (65.5/58.9/29.5 pct vs 66.9 all-LRU), so pinning belongs in the RAM tier where it costs the LRU nothing - the live layout already does that; no code change'
git commit -m $msg
Write-Output '--- after:'
git log --oneline -1
git status --porcelain docs/STATUS.md
git diff --cached --stat
git rev-list --count origin/main..HEAD
