Set-Location J:\ShadowZero
cmd /c "git show HEAD:docs/STATUS.md > target\bench\head295.bin"
$t = [IO.File]::ReadAllText('J:\ShadowZero\target\bench\head295.bin')
$lines = $t -split "`n"
if ($lines[-1] -eq '') { $lines = $lines[0..($lines.Count - 2)] }
"blob lines (LF-split, no phantom): $($lines.Count)"
"last line: " + $lines[-1]
$i = 0
foreach ($l in $lines) { $i++; if ($l -match '^## 2026-12-06 - 29[45]\.') { "header at line $i : $l" } }
"CRs in blob: " + ([regex]::Matches($t, "`r")).Count
