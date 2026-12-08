# Facts for staging STATUS 280: HEAD blob line numbers + context around my 3 engine hunks.
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero

"--- HEAD STATUS.md blob ---"
$st = git cat-file blob HEAD:docs/STATUS.md
$stl = ($st -join "`n") -split "`n"
"lines: $($stl.Count)"
"last line: $($stl[-1].Substring(0, [Math]::Min(80, $stl[-1].Length)))"
$idx279 = @($stl | Select-String -Pattern '\(279\)' | ForEach-Object { $_.LineNumber })
"(279) at lines: $($idx279 -join ',')"

"--- HEAD USAGE.md blob ---"
$us = git cat-file blob HEAD:docs/USAGE.md
$usl = ($us -join "`n") -split "`n"
"lines: $($usl.Count)"
$fm = @($usl | Select-String -Pattern 'SHADOWZERO_FOLD_MERGE' | ForEach-Object { $_.LineNumber })
"SHADOWZERO_FOLD_MERGE at lines: $($fm -join ',')"
$ff = @($usl | Select-String -Pattern 'SHADOWZERO_FOLD_FILES' | ForEach-Object { $_.LineNumber })
"SHADOWZERO_FOLD_FILES at lines: $($ff -join ',')"
$mc = @($usl | Select-String -Pattern 'SHADOWZERO_MICROCOMPACT' | ForEach-Object { $_.LineNumber })
"MICROCOMPACT already in HEAD: $($mc.Count -gt 0)"

"--- engine.rs diff with 3 lines of context around my hunks ---"
git diff -U3 -- crates/shadowzero-serve/src/engine.rs | Select-String -Pattern '^@@' -Context 0,0 | ForEach-Object { $_.Line }
