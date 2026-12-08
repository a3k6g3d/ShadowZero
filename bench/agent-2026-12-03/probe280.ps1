# Classify engine.rs hunks against HEAD 624be2b by MY 280 markers.
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$diff = git diff -U0 -- crates/shadowzero-serve/src/engine.rs | Out-String
$lines = $diff -split "`r?`n"
$markers = @(
  'STATUS 280', 'cleared_tool_output', 'SHADOWZERO_MICROCOMPACT', 'microcompact_on',
  'clearable', 'last_non_tool', 'cleared to save context', 'call recall with id',
  'fit_context_microcompact_clears', 'MICROCOMPACT', 'microcompact',
  'tool_response>', 'comp_small', 'pad(150)', 'GO: the real task'
)
$hunks = @()
$cur = $null
foreach ($ln in $lines) {
  if ($ln -match '^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@') {
    if ($cur) { $hunks += ,$cur }
    $cur = [pscustomobject]@{ Old = [int]$Matches[1]; New = [int]$Matches[3]; Body = @() }
  } elseif ($cur) { $cur.Body += $ln }
}
if ($cur) { $hunks += ,$cur }
"total hunks: $($hunks.Count)"
foreach ($h in $hunks) {
  $added = ($h.Body | Where-Object { $_ -match '^\+' }) -join "`n"
  $hit = @()
  foreach ($m in $markers) { if ($added -match [regex]::Escape($m)) { $hit += $m } }
  $tag = if ($hit.Count -gt 0) { "MINE  [" + ($hit -join ',') + "]" } else { "other" }
  "old $($h.Old) new $($h.New)  $tag"
}
