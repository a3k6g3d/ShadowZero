Set-Location J:\ShadowZero
cmd /c "git show HEAD:docs/STATUS.md > bench\agent-2026-12-03\status_head302.txt"
$head = [IO.File]::ReadAllLines('bench\agent-2026-12-03\status_head302.txt')
Write-Host "HEAD STATUS lines: $($head.Count)"
Write-Host "last 3 lines:"
$head[-3..-1] | ForEach-Object { Write-Host "|$_" }
# find the 301 header line number
for ($i = $head.Count - 1; $i -ge 0; $i--) { if ($head[$i] -match '— 301\.') { Write-Host "301 header at line $($i+1): $($head[$i])"; break } }
