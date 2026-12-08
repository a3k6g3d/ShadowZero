Set-Location J:\ShadowZero
$msg = 'STATUS 313: RAM-tier size sweep on decode (8 arms, two interleaved passes) - tier 0 to 24 GiB = +38 pct decode (42.6 to 58.9 tok/s); VRAM hit rate flat at 88 pct in every arm, the win is misses served from RAM instead of the file (file wait per step 196 to 167 ms); 16 GiB captures most of it, 24 buys a little more; tier 0 also loses the DFlash draft tail'
git commit -m $msg
Write-Output '--- after:'
git status --porcelain docs/STATUS.md
git log --oneline -1
Write-Output '--- ahead/behind origin:'
git rev-list --left-right --count origin/main...HEAD
