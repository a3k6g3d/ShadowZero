# Fix commit 495d91e: HEAD's docs/STATUS.md blob ends with a stray "-" line instead of my entry 275
# (the staging script indexed a scalar string -> first char only). ui.rs's line is correct in HEAD.
# Rebuild STATUS.md's committed blob = parent blob + blank + full entry 275 line, reuse the good ui.rs blob, amend.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$dir = 'J:\ShadowZero\bench\agent-2026-12-03'
$enc1 = [System.Text.Encoding]::GetEncoding(28591)   # latin1: byte-for-char 1:1

# parent STATUS.md blob (pure LF, ends with entry 258)
cmd /c "git cat-file blob HEAD~1:docs/STATUS.md > `"$dir\raw_parent_status.txt`"" 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'cat-file parent failed' }
$parent = $enc1.GetString([System.IO.File]::ReadAllBytes("$dir\raw_parent_status.txt"))
$parent = $parent.Replace("`r`n", "`n").Replace("`r", "`n")
$crP = ([regex]::Matches($parent, [char]13)).Count
if ($crP -ne 0) { throw "parent blob has $crP CR" }
if (-not $parent.EndsWith("`n")) { $parent += "`n" }
Write-Host "parent blob: $($parent.Length) chars, ends with newline"

# my full entry line from the working tree (force array!)
$diskLines = @([System.IO.File]::ReadAllLines('docs\STATUS.md', $enc1))
$myEntry = @($diskLines | Where-Object { $_.StartsWith('- **2026-12-03 (275)') })
if ($myEntry.Count -ne 1) { throw "expected 1 entry-275 line, got $($myEntry.Count)" }
$entry = $myEntry[0]
Write-Host "entry line: $($entry.Length) chars, starts: $($entry.Substring(0,40))"

$final = $parent + "`n" + $entry + "`n"
$tmp = "$dir\status_fixed.lf"
[System.IO.File]::WriteAllBytes($tmp, $enc1.GetBytes($final))
$hStatus = (git hash-object -w --no-filters $tmp).Trim()
if (-not $hStatus) { throw 'hash-object status failed' }
Write-Host "STATUS.md fixed blob: $hStatus"

$hUi = '61ffe66a8eb442ce57c5ab41f4e797b0650d40f9'   # the good LF ui.rs blob from the previous fix run
# verify it really contains my line
cmd /c "git cat-file blob $hUi > `"$dir\ui_check.txt`"" 2>&1 | Out-Null
if (-not ([System.IO.File]::ReadAllText("$dir\ui_check.txt", $enc1)).Contains('never one to obey')) { throw 'ui blob missing my line' }

git read-tree 'HEAD~1'
if ($LASTEXITCODE -ne 0) { throw 'read-tree failed' }
git update-index --cacheinfo "100644,$hStatus,docs/STATUS.md"
git update-index --cacheinfo "100644,$hUi,crates/shadowzero-serve/src/ui.rs"
if ($LASTEXITCODE -ne 0) { throw 'update-index failed' }
git commit --amend -C HEAD | Select-Object -First 4
if ($LASTEXITCODE -ne 0) { throw 'amend failed' }

Write-Host '=== verify: entry in HEAD (want exit 0) ==='
git grep -q "2026-12-03 (275)" HEAD -- docs/STATUS.md
Write-Host "grep exit: $LASTEXITCODE"
Write-Host '=== HEAD tail 2 lines ==='
git show HEAD:docs/STATUS.md | Select-Object -Last 2 | ForEach-Object { $_.Substring(0,[Math]::Min(80,$_.Length)) }
Write-Host '=== eol (want i/lf) ==='
git ls-files --eol -- docs/STATUS.md crates/shadowzero-serve/src/ui.rs
Write-Host '=== commit stat ==='
git show --stat --format='%h %s' HEAD | Select-Object -First 6
