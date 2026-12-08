Set-Location J:\ShadowZero
$ErrorActionPreference = 'Stop'
cmd /c "git diff -U0 -- crates/shadowzero-serve/src/orchestrator.rs > bench\agent-2026-12-03\diff302.raw"
$raw = [IO.File]::ReadAllText('bench\agent-2026-12-03\diff302.raw')
if ($raw.Contains("`r")) { throw "CR in raw diff" }
$lines = $raw -split "`n"
# header = everything before the first @@
$hdr = @(); $i = 0
while ($lines[$i] -notmatch '^@@') { $hdr += $lines[$i]; $i++ }
# split into hunks
$hunks = @(); $cur = $null
for (; $i -lt $lines.Count; $i++) {
  $l = $lines[$i]
  if ($l -match '^@@ -(\d+)') {
    if ($cur) { $hunks += ,($cur -join "`n") }
    $cur = @($l)
  } elseif ($cur) { $cur += $l }
}
if ($cur) { $hunks += ,($cur -join "`n") }
$mine = @(136,997,999,1014,1048,1052,1059,2437)
$theirs = @(1127,1131,1147,2666)
$keep = @(); $skip = @()
foreach ($h in $hunks) {
  $start = [int]([regex]::Match($h, '^@@ -(\d+)').Groups[1].Value)
  if ($mine -contains $start) { $keep += $h }
  elseif ($theirs -contains $start) { $skip += $h }
  else { throw "unknown hunk start $start : $($h.Split("`n")[0])" }
}
Write-Host "keep $($keep.Count) skip $($skip.Count)"
$patch = ($hdr + $keep) -join "`n"
if (-not $patch.EndsWith("`n")) { $patch += "`n" }
[IO.File]::WriteAllText('bench\agent-2026-12-03\patch302-orch.patch', $patch)
cmd /c "git apply --cached --unidiff-zero bench\agent-2026-12-03\patch302-orch.patch"
if ($LASTEXITCODE -ne 0) { throw "apply failed $LASTEXITCODE" }
git diff --cached --stat
