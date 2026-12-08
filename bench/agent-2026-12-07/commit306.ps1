$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$msg = 'STATUS 306: VTIME re-measured on the current build - host still ~150 us a verify layer after the router wait (fetch copies 67, plan+upload 35, launches 38); shared-early and route_all wins confirmed, net host total unchanged vs 107; graph-replay copy-list lead gate OPEN (~18 percent of check time).'
cmd /c "git commit -m ""$msg""" | Out-String
git log -1 --oneline
git status --porcelain docs/STATUS.md
