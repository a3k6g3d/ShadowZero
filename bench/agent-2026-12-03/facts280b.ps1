$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
"--- HEAD line counts (via git show piped to Measure) ---"
$st = git show HEAD:docs/STATUS.md
"STATUS lines: " + ($st | Measure-Object -Line).Lines
$us = git show HEAD:docs/USAGE.md
"USAGE lines: " + ($us | Measure-Object -Line).Lines
"--- uniqueness checks in HEAD ---"
$eng = git show HEAD:crates/shadowzero-serve/src/engine.rs
"return Ok((msgs, imgs, 0)); count: " + (@($eng | Select-String -SimpleMatch 'return Ok((msgs, imgs, 0));')).Count
"fn cleared_tool_output in HEAD: " + (@($eng | Select-String -SimpleMatch 'fn cleared_tool_output').Count)
"fn shortened_tool_output lines: " + (@($eng | Select-String -SimpleMatch 'fn shortened_tool_output' | ForEach-Object { $_.LineNumber }) -join ',')
"--- HEAD USAGE rows around 150-156 ---"
$usi = git show HEAD:docs/USAGE.md
$i = 0
foreach ($ln in $usi) { $i++; if ($i -ge 150 -and $i -le 156) { "{0}: {1}" -f $i, $ln.Substring(0, [Math]::Min(70, $ln.Length)) } }
"--- worktree USAGE rows around 152-158 ---"
$wt = [IO.File]::ReadAllLines("docs/USAGE.md")
for ($j = 152; $j -le 158; $j++) { "{0}: {1}" -f $j, $wt[$j-1].Substring(0, [Math]::Min(70, $wt[$j-1].Length)) }
"--- worktree USAGE MICROCOMPACT full row ---"
$mc = $wt | Select-String -SimpleMatch 'SHADOWZERO_MICROCOMPACT' | Select-Object -First 1
"line $($mc.LineNumber):"
$mc.Line
