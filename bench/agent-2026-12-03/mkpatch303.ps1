Set-Location J:\ShadowZero
$total = @(git show HEAD:docs/STATUS.md) -join "`n"
$lines = ($total -split "`n" | Where-Object { $_ -ne "" -or $true })
# git show gives raw LF; count lines the same way as before:
$totalLines = @(git show HEAD:docs/STATUS.md).Count
Write-Output "HEAD STATUS lines: $totalLines"
$entry = [System.IO.File]::ReadAllText("J:\ShadowZero\bench\agent-2026-12-03\entry303.txt") -replace "`r",""
$n = ($entry -split "`n").Count
if ($entry.EndsWith("`n")) { $n -= 1 }
Write-Output "entry lines: $n"
# guard: check line 2685-2695 of HEAD blob are the tail of 302
$blob = git show HEAD:docs/STATUS.md
$arr = $blob -split "`n"
Write-Output "tail lines around boundary:"
$arr[($totalLines-6)..($totalLines-1)] | ForEach-Object { Write-Output $_ }
$patch = "diff --git a/docs/STATUS.md b/docs/STATUS.md`n--- a/docs/STATUS.md`n+++ b/docs/STATUS.md`n@@ -$totalLines,0 +$($totalLines+1),$n @@`n" + (($entry -split "`n" | ForEach-Object { "+" + $_ }) -join "`n") + "`n"
[System.IO.File]::WriteAllText("J:\ShadowZero\bench\agent-2026-12-03\s303.patch", $patch)
git apply --cached --unidiff-zero -- bench/agent-2026-12-03/s303.patch
if ($LASTEXITCODE -ne 0) { Write-Output "STATUS APPLY FAILED $LASTEXITCODE"; exit 1 }
$staged = git show :docs/STATUS.md
Write-Output "staged STATUS lines: $(@($staged).Count)"
cmd /c "git cat-file blob :docs/STATUS.md > bench\agent-2026-12-03\st303.bin"
$raw = [System.IO.File]::ReadAllBytes("J:\ShadowZero\bench\agent-2026-12-03\st303.bin")
$cr = ($raw | Where-Object { $_ -eq 13 }).Count
Write-Output "staged STATUS CR count: $cr"
cmd /c "git cat-file blob :crates/shadowzero-serve/src/webtools.rs > bench\agent-2026-12-03\swt303.bin"
$raw2 = [System.IO.File]::ReadAllBytes("J:\ShadowZero\bench\agent-2026-12-03\swt303.bin")
$cr2 = ($raw2 | Where-Object { $_ -eq 13 }).Count
Write-Output "staged webtools CR count: $cr2"
git diff --cached --stat
