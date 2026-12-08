Set-Location J:\ShadowZero
$e = [IO.File]::ReadAllText('bench\agent-2026-12-07\entry311.txt')
$e = $e.Replace("`r", "")
[IO.File]::WriteAllText('bench\agent-2026-12-07\entry311.txt', $e)
$total = @(git show HEAD:docs/STATUS.md).Count
$lines = @($e -split "`n")
if ($lines[-1] -eq '') { $lines = $lines[0..($lines.Count - 2)] }
$N = $lines.Count
$patch = @('diff --git a/docs/STATUS.md b/docs/STATUS.md', '--- a/docs/STATUS.md', '+++ b/docs/STATUS.md', ("@@ -{0},0 +{1},{2} @@" -f $total, ($total + 1), $N)) + ($lines | ForEach-Object { "+$_" })
$raw = ($patch -join "`n") + "`n"
[IO.File]::WriteAllText('bench\agent-2026-12-07\patch311.raw', $raw)
$cr = ([regex]::Matches($raw, "`r")).Count
Write-Output ("total={0} N={1} CR={2}" -f $total, $N, $cr)
if ($cr -ne 0) { Write-Output 'ABORT: CR found'; exit 1 }
cmd /c "git apply --cached --unidiff-zero bench\agent-2026-12-07\patch311.raw"
Write-Output '--- status of that path:'
git status --porcelain docs/STATUS.md
Write-Output '--- staged stat:'
git diff --cached --stat
cmd /c "git cat-file blob :docs/STATUS.md > bench\agent-2026-12-07\status_staged_311.bin"
$t = [IO.File]::ReadAllText('bench\agent-2026-12-07\status_staged_311.bin')
Write-Output ("staged blob {0} B lines {1} CR {2}" -f (Get-Item 'bench\agent-2026-12-07\status_staged_311.bin').Length, @($t -split "`n").Count, ([regex]::Matches($t, "`r")).Count)
