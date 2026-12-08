# Verify the staged blobs: my markers present, other agents' markers absent, 0 CR.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$enc = New-Object System.Text.UTF8Encoding($false)
function StagedBytes([string]$path) {
  $h = (git rev-parse ":$path")
  $tmp = "bench\agent-2026-12-03\staged_tmp.bin"
  cmd /c "git cat-file blob $h > $tmp 2>nul"
  return [IO.File]::ReadAllBytes($tmp)
}
foreach ($p in @('crates/shadowzero-serve/src/engine.rs','docs/STATUS.md','docs/USAGE.md')) {
  $b = StagedBytes $p
  $cr = 0; foreach ($x in $b) { if ($x -eq 13) { $cr++ } }
  $t = $enc.GetString($b)
  if ($t.Contains([char]0xFFFD)) { throw "${p}: staged blob does not decode as UTF-8" }
  Write-Host ("{0}: bytes {1}; CR {2}" -f $p, $b.Length, $cr)
  foreach ($m in @('cleared_tool_output','SHADOWZERO_MICROCOMPACT','fit_context_microcompact_clears','(280):')) {
    $c = ([regex]::Matches($t, [regex]::Escape($m))).Count
    Write-Host ("  mine [{0}] x{1}" -f $m, $c)
  }
  foreach ($m in @('TokenBytes','save_auto_profile','constraint.as_mut','let inflight','SHADOWZERO_KV_QUANT','SHRP','Gamma','turbo_kv')) {
    $c = ([regex]::Matches($t, [regex]::Escape($m))).Count
    if ($c -gt 0) { Write-Host ("  OTHER [{0}] x{1}  <-- LEAK" -f $m, $c) }
  }
}
$lines = @((git rev-parse ':crates/shadowzero-serve/src/engine.rs'), (git rev-parse ':docs/STATUS.md'), (git rev-parse ':docs/USAGE.md'))
$h = (git rev-parse ':crates/shadowzero-serve/src/engine.rs')
$tmp = 'bench\agent-2026-12-03\staged_eng.txt'
cmd /c "git cat-file blob $h > $tmp 2>nul"
$lc = @(Get-Content $tmp).Count
Write-Host "staged engine.rs lines: $lc (want 5208)"
