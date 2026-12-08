$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
# Byte check: my worktree microcompact block's tool_response spellings vs HEAD's engine.rs spellings.
$wt = [IO.File]::ReadAllBytes("crates/shadowzero-serve/src/engine.rs")
$wtRaw = [Text.Encoding]::UTF8.GetString($wt)
$wtLines = $wtRaw -split "`n"
"worktree engine.rs lines: " + $wtLines.Count
for ($i = 2436; $i -le 2444; $i++) {
  $ln = $wtLines[$i-1]
  $bytes = [Text.Encoding]::UTF8.GetBytes($ln)
  $hex = ($bytes | ForEach-Object { $_.ToString("X2") }) -join ' '
  "WT {0}: {1}" -f $i, $hex.Substring(0, [Math]::Min(120, $hex.Length))
}
"--- HEAD engine.rs tool_response occurrences ---"
$head = git show HEAD:crates/shadowzero-serve/src/engine.rs
$i = 0
foreach ($ln in $head) {
  $i++
  if ($ln -match 'tool_response') {
    $bytes = [Text.Encoding]::UTF8.GetBytes($ln.Trim())
    $hex = ($bytes | ForEach-Object { $_.ToString("X2") }) -join ' '
    "HEAD {0}: {1}" -f $i, $hex.Substring(0, [Math]::Min(120, $hex.Length))
  }
}
"--- worktree tool_response occurrences outside my block (2436-2444) ---"
$i = 0
foreach ($ln in $wtLines) {
  $i++
  if (($ln -match 'tool_response') -and -not ($i -ge 2436 -and $i -le 2444)) {
    $bytes = [Text.Encoding]::UTF8.GetBytes($ln.Trim())
    $hex = ($bytes | ForEach-Object { $_.ToString("X2") }) -join ' '
    "WT {0}: {1}" -f $i, $hex.Substring(0, [Math]::Min(120, $hex.Length))
  }
}
