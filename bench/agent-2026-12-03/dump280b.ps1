# Dump full bodies of every hunk with old-line in 2300..2560 (my region + neighbours).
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
foreach ($h in $hunks) {
  if ($h.Old -ge 2300 -and $h.Old -le 2560) {
    "=== old $($h.Old) new $($h.New) ==="
    $h.Body | ForEach-Object { "  |$_" }
  }
}
