$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$entry = 'bench\agent-2026-12-08\entry315.txt'
$raw = [IO.File]::ReadAllText($entry) -replace "`r", ''
[IO.File]::WriteAllText($entry, $raw)
$lines = @($raw -split "`n")
while ($lines.Count -gt 0 -and $lines[-1] -eq '') { $lines = $lines[0..($lines.Count-2)] }
$N = $lines.Count
$total = @(git show HEAD:docs/STATUS.md).Count
Write-Host "total=$total N=$N CR=$(([IO.File]::ReadAllText($entry) -match "`r"))"
$header = "@@ -$total,0 +$($total+1),$N @@"
$body = ($lines -join "`n") + "`n"
$patch = "diff --git a/docs/STATUS.md b/docs/STATUS.md`n--- a/docs/STATUS.md`n+++ b/docs/STATUS.md`n$header`n" + (($body -split "`n" | Where-Object { $_ -ne '' -or $false } | ForEach-Object { "+$_`n" }) -join '')
if ($body.Trim() -eq '') { } # no-op
# rebuild body: every line of the entry becomes an addition (entry already has no CR)
$plus = ''
foreach ($ln in $lines) { $plus += "+$ln`n" }
$patch = "diff --git a/docs/STATUS.md b/docs/STATUS.md`n--- a/docs/STATUS.md`n+++ b/docs/STATUS.md`n$header`n$plus"
[IO.File]::WriteAllText('bench\agent-2026-12-08\patch315.raw', $patch)
cmd /c "git apply --cached --unidiff-zero bench\agent-2026-12-08\patch315.raw"
if ($LASTEXITCODE -ne 0) { throw "apply failed $LASTEXITCODE" }
git status --short -- docs/STATUS.md
git diff --cached --stat
cmd /c "git cat-file blob :docs/STATUS.md > bench\agent-2026-12-08\status_staged_315.bin"
$bin = [IO.File]::ReadAllBytes('bench\agent-2026-12-08\status_staged_315.bin')
$cr = 0; foreach ($b in $bin) { if ($b -eq 13) { $cr++ } }
$txt = [Text.Encoding]::UTF8.GetString($bin)
$cnt = @($txt -split "`n").Count
Write-Host "staged blob $($bin.Length) B lines=$cnt CR=$cr"
