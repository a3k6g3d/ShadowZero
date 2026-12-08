Set-Location J:\ShadowZero
$msg = "STATUS 314: RAM-tier fill order read end to end - already hot-first from the placement prior (RamTier::fill walks ranked() order, breaks at the byte budget), the live 8081 gets it from the fastest-mode default profile; no code change; the knob left is prior freshness/coverage (5632-token SHRC behind a 22.57 GiB tier), unquantified"
git commit -m $msg
Write-Output '--- after:'
git status --porcelain docs/STATUS.md
git log --oneline -1
git diff --cached --stat
Write-Output '--- ahead/behind origin:'
git rev-list --left-right --count origin/main...HEAD
