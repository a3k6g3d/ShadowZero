Set-Location J:\ShadowZero
$msg = 'STATUS 310: nsys capture of the prompt path - the staged-copy half rate is contention with compute (78-84% overlap measured), not plumbing; room is bytes over the link, not rate'
cmd /c ('git commit -m "' + $msg + '"')
Write-Output '--- after:'
git log --oneline -1
git status --porcelain docs/STATUS.md
git diff --cached --stat
