# Compare the doc-comment line bytes (worktree vs HEAD blob) around the re-added line after cleared_tool_output.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$wt = [IO.File]::ReadAllBytes('crates\shadowzero-serve\src\engine.rs')
$wtTxt = [Text.Encoding]::UTF8.GetString($wt)
$wtLines = $wtTxt -split "`n"
# find the doc comment line in the worktree
$idx = 0..($wtLines.Count-1) | Where-Object { $wtLines[$_] -match 'Clean assistant prose for rolling conversation summary' }
foreach ($i in $idx) {
  $ln = $wtLines[$i]
  $bytes = [Text.Encoding]::UTF8.GetBytes($ln)
  $hex = ($bytes | ForEach-Object { $_.ToString('X2') }) -join ' '
  Write-Host ("worktree line {0}: chars {1}" -f ($i+1), $ln.Length)
  Write-Host ("  hex: {0}" -f $hex.Substring(0, [Math]::Min(120, $hex.Length)))
}
# HEAD blob
cmd /c 'git show HEAD:crates/shadowzero-serve/src/engine.rs > bench\agent-2026-12-03\head_eng280.raw 2>nul'
$hb = [IO.File]::ReadAllBytes('bench\agent-2026-12-03\head_eng280.raw')
$htxt = [Text.Encoding]::UTF8.GetString($hb)
$hlines = $htxt -split "`n"
$hi = 0..($hlines.Count-1) | Where-Object { $hlines[$_] -match 'Clean assistant prose for rolling conversation summary' }
foreach ($i in $hi) {
  $ln = $hlines[$i]
  $bytes = [Text.Encoding]::UTF8.GetBytes($ln)
  $hex = ($bytes | ForEach-Object { $_.ToString('X2') }) -join ' '
  Write-Host ("HEAD line {0}: chars {1}" -f ($i+1), $ln.Length)
  Write-Host ("  hex: {0}" -f $hex.Substring(0, [Math]::Min(120, $hex.Length)))
}
# patch file line 21 (0-based 20)
$pb = [IO.File]::ReadAllBytes('bench\agent-2026-12-03\p280_all.patch')
$ptxt = [Text.Encoding]::UTF8.GetString($pb)
$plines = $ptxt -split "`n"
$pl = $plines[20]
$pbytes = [Text.Encoding]::UTF8.GetBytes($pl)
Write-Host ("patch line 21: {0}" -f (($pbytes | ForEach-Object { $_.ToString('X2') }) -join ' ').Substring(0,120))
