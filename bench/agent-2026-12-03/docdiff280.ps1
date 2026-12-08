# Show the full text + full hex of the doc-comment line in worktree vs HEAD, to find the difference.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$wt = [Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes('crates\shadowzero-serve\src\engine.rs')) -split "`n"
cmd /c 'git show HEAD:crates/shadowzero-serve/src/engine.rs > bench\agent-2026-12-03\head_eng280.raw 2>nul'
$hd = [Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes('bench\agent-2026-12-03\head_eng280.raw')) -split "`n"
$wi = ($wt | Select-String -Pattern 'Clean assistant prose for rolling' | Select-Object -First 1).LineNumber
$hi = ($hd | Select-String -Pattern 'Clean assistant prose for rolling' | Select-Object -First 1).LineNumber
$w = $wt[$wi-1]; $h = $hd[$hi-1]
Write-Host "worktree line ${wi}:"; Write-Host "  [$w]"
Write-Host "HEAD line ${hi}:";     Write-Host "  [$h]"
Write-Host ("worktree hex tail: " + (([Text.Encoding]::UTF8.GetBytes($w) | ForEach-Object { $_.ToString('X2') }) -join ' '))
Write-Host ("HEAD hex tail:     " + (([Text.Encoding]::UTF8.GetBytes($h) | ForEach-Object { $_.ToString('X2') }) -join ' '))
Write-Host ("identical: " + ($w -eq $h))
