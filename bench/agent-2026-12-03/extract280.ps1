# Extract MY 4 engine.rs hunks (vs HEAD 624be2b) into a file for inspection.
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$diff = git diff -U0 -- crates/shadowzero-serve/src/engine.rs | Out-String
$lines = $diff -split "`r?`n"
$hunks = @()
$cur = $null
foreach ($ln in $lines) {
  if ($ln -match '^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@') {
    if ($cur) { $hunks += ,$cur }
    $cur = [pscustomobject]@{ Old = [int]$Matches[1]; OldN = $(if ($Matches[2]) { [int]$Matches[2] } else { 1 }); New = [int]$Matches[3]; NewN = $(if ($Matches[4]) { [int]$Matches[4] } else { 1 }); Body = @() }
  } elseif ($cur) { $cur.Body += $ln }
}
if ($cur) { $hunks += ,$cur }
$keep = @()
foreach ($h in $hunks) {
  $added = ($h.Body | Where-Object { $_ -match '^\+' }) -join "`n"
  $removed = ($h.Body | Where-Object { $_ -match '^-' }) -join "`n"
  $mine = ($added -match 'cleared_tool_output' -or $added -match 'MICROCOMPACT' -or $added -match 'compacted_turns\)\);' -or $added -match 'fit_context_microcompact_clears')
  if ($mine) { $keep += ,$h }
}
"keeping $($keep.Count) hunks"
$out = New-Object System.Collections.Generic.List[string]
foreach ($h in $keep) {
  $out.Add("@@ -" + $h.Old + "," + $h.OldN + " +" + $h.New + "," + $h.NewN + " @@")
  foreach ($b in $h.Body) { $out.Add($b) }
}
[IO.File]::WriteAllText("bench/agent-2026-12-03/eng280_raw.txt", ($out -join "`n") + "`n")
"written bench/agent-2026-12-03/eng280_raw.txt lines: $($out.Count)"
foreach ($h in $keep) { "hunk old $($h.Old),$($h.OldN) new $($h.New),$($h.NewN)" }
