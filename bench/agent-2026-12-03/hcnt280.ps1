$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$b = git cat-file blob HEAD:crates/shadowzero-serve/src/engine.rs
$t = $b -join [char]10
"merge_out count: " + ([regex]::Matches($t, 'merge_out')).Count
"STATUS 279 count: " + ([regex]::Matches($t, 'STATUS 279')).Count
"cleared_tool_output count: " + ([regex]::Matches($t, 'cleared_tool_output')).Count
"CR bytes: " + ([regex]::Matches($t, [char]13)).Count
"lines: " + ($t -split [char]10).Count
