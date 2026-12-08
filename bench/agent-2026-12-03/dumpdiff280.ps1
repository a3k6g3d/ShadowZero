# Write the engine.rs diff (raw bytes from git, no PowerShell encoding in the way) and report CR count.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
cmd /c 'git diff -U0 -- crates/shadowzero-serve/src/engine.rs > bench\agent-2026-12-03\eng280.diff 2>nul'
$b = [IO.File]::ReadAllBytes('J:\ShadowZero\bench\agent-2026-12-03\eng280.diff')
$cr = 0
foreach ($x in $b) { if ($x -eq 13) { $cr++ } }
Write-Host ("eng280.diff bytes: {0}; CR bytes: {1}" -f $b.Length, $cr)
# hunk count
$txt = [Text.Encoding]::UTF8.GetString($b)
$n = ([regex]::Matches($txt, '(?m)^@@ ')).Count
Write-Host "hunks: $n"
