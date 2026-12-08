# Fix commit 1ed11da: my staged blobs got CRLF line endings (patch was CRLF, index blobs are LF),
# which makes git treat those files as CRLF and churn whole-file diffs.
# Rebuild the two committed blobs as pure LF, reset the index to the parent tree, re-amend.
# No stash, no reset of the working tree: other agents' edits live only in the worktree.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$dir = 'J:\ShadowZero\bench\agent-2026-12-03'
$paths = @('docs/STATUS.md', 'crates/shadowzero-serve/src/ui.rs')

# 0. confirm nothing else is staged besides my two files (index vs HEAD)
$staged = git diff --cached --name-only
if ($staged) { Write-Host "staged now: $staged" }

# 1. rebuild each committed blob without CR bytes
$hashes = @{}
foreach ($p in $paths) {
    $tmp = Join-Path $dir ('raw_' + ($p -replace '[/\\]', '_'))
    cmd /c "git cat-file blob HEAD:$p > `"$tmp`"" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "cat-file $p failed" }
    # latin1 (28591) maps every byte 1:1 to a char, so text ops are byte-safe
    $enc1 = [System.Text.Encoding]::GetEncoding(28591)
    $txt = $enc1.GetString([System.IO.File]::ReadAllBytes($tmp))
    Write-Host "$p : $($txt.Length) bytes, $(([regex]::Matches($txt,[char]13)).Count) CR"
    $txtLF = $txt.Replace("`r`n", "`n").Replace("`r", "`n")
    $tmp2 = $tmp + '.lf'
    [System.IO.File]::WriteAllBytes($tmp2, $enc1.GetBytes($txtLF))
    $h = (git hash-object -w --no-filters $tmp2).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $h) { throw "hash-object $p failed" }
    $hashes[$p] = $h
    Write-Host "$p -> blob $h"
}

# 2. index := parent tree, then my two fixed blobs on top
git read-tree 'HEAD~1'
if ($LASTEXITCODE -ne 0) { throw 'read-tree failed' }
foreach ($p in $paths) {
    git update-index --cacheinfo "100644,$($hashes[$p]),$p"
    if ($LASTEXITCODE -ne 0) { throw "update-index $p failed" }
}

# 3. amend my commit (message kept) with the fixed tree
git commit --amend -C HEAD | Select-Object -First 4
if ($LASTEXITCODE -ne 0) { throw 'amend failed' }

# 4. verify
Write-Host '=== ls-files --eol (want i/lf) ==='
git ls-files --eol -- $paths
Write-Host '=== commit stat ==='
git show --stat HEAD | Select-Object -First 8
Write-Host '=== worktree-vs-HEAD diff of my two lines (want 0) ==='
(git diff HEAD -- $paths | Select-String -Pattern 'never one to obey|2026-12-03 \(275\)' | Measure-Object).Count
Write-Host '=== numstat vs HEAD (other agents only) ==='
git diff --numstat -- $paths
