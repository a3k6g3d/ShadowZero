# Stage ONLY Shadow's own changes for STATUS 277 (file-state carry-forward across folds):
#  - engine.rs: hunks whose body carries my markers (other agents' grammar/auto-profile hunks are left out)
#  - docs/USAGE.md: the hunk adding the SHADOWZERO_FOLD_FILES row
#  - docs/STATUS.md: crafted hunk adding blank + entry 277 after HEAD's last line (entry 276)
# LF-only patch (a CRLF patch made CRLF index blobs before). Run on a CLEAN index.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$dir = 'J:\ShadowZero\bench\agent-2026-12-03'
$enc = New-Object System.Text.UTF8Encoding($false)
$markers = @('STATUS 277', 'fold_files_on', 'files_note', 'fold_touch', 'SHADOWZERO_FOLD_FILES', 'fit_context_fold_carries')

$out = New-Object System.Collections.Generic.List[string]

function Split-Hunks([string]$txt, [string]$label) {
    if ($txt.Contains([char]13)) { throw "$label diff carries CR bytes" }
    $lines = $txt -split "`n"
    $hdr = $null; $cur = $null; $curNew = -1
    $hunks = New-Object System.Collections.Generic.List[object]
    foreach ($ln in $lines) {
        if ($ln -match '^@@ -\d+(,\d+)? \+(\d+)') {
            if ($null -ne $cur) { $hunks.Add(@{ hdr = $hdr; body = $cur; new = $curNew }) }
            $curNew = [int]$Matches[2]
            $cur = New-Object System.Collections.Generic.List[string]
            $cur.Add($ln)
        }
        elseif ($ln -match '^diff --git ') { $hdr = New-Object System.Collections.Generic.List[string]; $hdr.Add($ln) }
        elseif ($null -ne $cur) { $cur.Add($ln) }
        elseif ($null -ne $hdr -and $ln -match '^(index |--- |\+\+\+ )') { $hdr.Add($ln) }
    }
    if ($null -ne $cur) { $hunks.Add(@{ hdr = $hdr; body = $cur; new = $curNew }) }
    return ,$hunks
}

# --- engine.rs: pick hunks by marker text in their body ---
git diff -U0 --output="$dir\eng277.diff" -- crates/shadowzero-serve/src/engine.rs
if ($LASTEXITCODE -ne 0) { throw 'git diff engine.rs failed' }
$etxt = [System.IO.File]::ReadAllText("$dir\eng277.diff", $enc)
$hunks = Split-Hunks $etxt 'engine.rs'
$kept = 0
foreach ($h in $hunks) {
    $body = ($h.body -join "`n")
    $mine = $false
    foreach ($m in $markers) { if ($body.Contains($m)) { $mine = $true; break } }
    if ($mine) {
        foreach ($x in $h.hdr) { $out.Add($x) }
        foreach ($x in $h.body) { $out.Add($x) }
        $kept++
        Write-Host "  kept engine hunk at new-line $($h.new)"
    }
}
Write-Host "engine.rs hunks kept: $kept of $($hunks.Count) (want 5)"
if ($kept -ne 5) { throw "expected 5 engine.rs hunks, got $kept" }
foreach ($m in $markers) {
    $found = $false
    foreach ($h in $hunks) { if ($h.body -join "`n" | Select-String -SimpleMatch -Quiet $m) { } }
}

# --- docs/USAGE.md: pick the hunk carrying SHADOWZERO_FOLD_FILES ---
git diff -U0 --output="$dir\usage277.diff" -- docs/USAGE.md
if ($LASTEXITCODE -ne 0) { throw 'git diff USAGE.md failed' }
$utxt = [System.IO.File]::ReadAllText("$dir\usage277.diff", $enc)
$hunks = Split-Hunks $utxt 'USAGE.md'
$keptU = 0
foreach ($h in $hunks) {
    if (($h.body -join "`n").Contains('SHADOWZERO_FOLD_FILES')) {
        foreach ($x in $h.hdr) { $out.Add($x) }
        foreach ($x in $h.body) { $out.Add($x) }
        $keptU++
        Write-Host "  kept USAGE hunk at new-line $($h.new)"
    }
}
Write-Host "USAGE.md hunks kept: $keptU of $($hunks.Count) (want 1)"
if ($keptU -ne 1) { throw "expected 1 USAGE.md hunk, got $keptU" }

# --- STATUS.md: blank + entry 277 after HEAD's last line (entry 276) ---
$headLines = @(git show HEAD:docs/STATUS.md)
Write-Host "HEAD STATUS.md lines: $($headLines.Count); last starts: $($headLines[-1].Substring(0,40))"
if ($headLines[-1].StartsWith('- **2026-12-03 (276)')) { } else { throw 'HEAD STATUS.md does not end with entry 276' }
$entry = [System.IO.File]::ReadAllText("$dir\entry277.txt", $enc).TrimEnd("`r", "`n")
if ($entry.Contains([char]13) -or $entry.Contains("`n")) { throw 'entry277.txt is not one single line' }
$out.Add('diff --git a/docs/STATUS.md b/docs/STATUS.md')
$out.Add('--- a/docs/STATUS.md')
$out.Add('+++ b/docs/STATUS.md')
$out.Add("@@ -$($headLines.Count),0 +$($headLines.Count + 1),2 @@")
$out.Add('+')
$out.Add('+' + $entry)

$patch = "$dir\my_hunks277.patch"
[System.IO.File]::WriteAllText($patch, (($out -join "`n") + "`n"), $enc)
Write-Host "patch written: $patch ($($out.Count) lines, LF only)"

git apply --cached --unidiff-zero --recount --ignore-whitespace --whitespace=nowarn $patch
if ($LASTEXITCODE -ne 0) { throw 'git apply --cached FAILED' }
Write-Host '--- staged (index vs HEAD) ---'
git diff --cached --stat
