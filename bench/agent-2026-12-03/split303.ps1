Set-Location J:\ShadowZero
# Stage webtools.rs whole (clean at HEAD, all mine)
git add -- crates/shadowzero-serve/src/webtools.rs
# USAGE.md: keep only my hunk (the one whose added lines mention SHADOWZERO_WEB_READER)
$raw = (git diff -U0 -- docs/USAGE.md) -join "`n"
$hunks = $raw -split '(?m)^@@ ' | Where-Object { $_.Trim().Length -gt 0 }
$keep = New-Object System.Collections.Generic.List[string]
foreach ($h in $hunks) {
  if ($h -match 'SHADOWZERO_WEB_READER') { $keep.Add($h) }
}
$hdr = ($raw -split "`n")[0..3] -join "`n"
$body = ($keep | ForEach-Object { "@@ " + $_.TrimEnd() }) -join "`n"
$patch = $hdr + "`n" + $body + "`n"
[System.IO.File]::WriteAllText("J:\ShadowZero\bench\agent-2026-12-03\u303.patch", ($patch -replace "`r",""))
git apply --cached --unidiff-zero -- bench/agent-2026-12-03/u303.patch
if ($LASTEXITCODE -ne 0) { Write-Output "APPLY FAILED $LASTEXITCODE"; git diff --cached --stat; exit 1 }
git diff --cached --stat
Write-Output "=== unstaged USAGE hunks left:"
git diff -U0 -- docs/USAGE.md | Select-String '^@@' | ForEach-Object { $_.Line }
Write-Output "=== staged files:"
git diff --cached --name-only
