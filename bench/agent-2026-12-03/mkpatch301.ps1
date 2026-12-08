# STATUS 301 commit: pure-add STATUS entry only (needle 8/8 on rebuilt 8081 + push).
Set-Location J:\ShadowZero
$head = @(git show HEAD:docs/STATUS.md).Count
"HEAD STATUS lines: $head"
if ($head -lt 2620 -or $head -gt 2635) { "UNEXPECTED HEAD STATUS LENGTH - abort"; exit 1 }
$entry = [IO.File]::ReadAllText('J:\ShadowZero\bench\agent-2026-12-03\entry301.txt')
$lines = $entry -split "`n"
if ($lines[-1] -eq '') { $lines = $lines[0..($lines.Count - 2)] }
"entry lines: $($lines.Count)"
$add = ($lines | ForEach-Object { "+" + $_ }) -join "`n"
$sb = New-Object Text.StringBuilder
[void]$sb.AppendLine('diff --git a/docs/STATUS.md b/docs/STATUS.md')
[void]$sb.AppendLine('--- a/docs/STATUS.md')
[void]$sb.AppendLine('+++ b/docs/STATUS.md')
[void]$sb.AppendLine("@@ -$head,0 +$($head+1),$($lines.Count) @@")
[void]$sb.AppendLine($add)
[void]$sb.AppendLine('')
[IO.File]::WriteAllText('J:\ShadowZero\target\bench\p301s.patch', $sb.ToString().Replace("`r`n", "`n"))
"STATUS patch CRs: " + ([regex]::Matches([IO.File]::ReadAllText('J:\ShadowZero\target\bench\p301s.patch'), "`r")).Count
cmd /c "git apply --cached --unidiff-zero target\bench\p301s.patch"
if ($LASTEXITCODE -ne 0) { "STATUS PATCH FAILED"; exit 1 }
"--- staged ---"
git diff --cached --stat
"--- staged STATUS blob CR count ---"
cmd /c "git cat-file blob :docs/STATUS.md > target\bench\staged301.txt"
"CRs: " + ([regex]::Matches([IO.File]::ReadAllText('J:\ShadowZero\target\bench\staged301.txt'), "`r")).Count
"lines staged: " + @(Get-Content target\bench\staged301.txt).Count
