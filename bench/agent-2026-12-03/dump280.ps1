# Dump the bodies of the ambiguous hunks (tagged mine only by tool_response>/pad(150)).
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$diff = git diff -U0 -- crates/shadowzero-serve/src/engine.rs | Out-String
$lines = $diff -split "`r?`n"
$hunks = @()
$cur = $null
foreach ($ln in $lines) {
  if ($ln -match '^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@') {
    if ($cur) { $hunks += ,$cur }
    $cur = [pscustomobject]@{ Old = [int]$Matches[1]; New = [int]$Matches[3]; Body = @() }
  } elseif ($cur) { $cur.Body += $ln }
}
if ($cur) { $hunks += ,$cur }
$strong = @(
  'STATUS 280', 'cleared_tool_output', 'SHADOWZERO_MICROCOMPACT', 'microcompact_on',
  'clearable', 'last_non_tool', 'cleared to save context', 'call recall with id',
  'fit_context_microcompact_clears', 'comp_small'
)
foreach ($h in $hunks) {
  $added = ($h.Body | Where-Object { $_ -match '^\+' }) -join "`n"
  $hasStrong = $false
  foreach ($m in $strong) { if ($added -match [regex]::Escape($m)) { $hasStrong = $true } }
  $weak = ($added -match 'tool_response\>' -or $added -match 'pad\(150\)')
  if ($weak -and -not $hasStrong) {
    "=== old $($h.Old) new $($h.New) ==="
    $h.Body | ForEach-Object { "  $_" }
  }
}
