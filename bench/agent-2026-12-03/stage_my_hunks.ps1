# Stage ONLY Shadow's own changes (no stash/reset, index-only commit follows):
#  - ui.rs: only the EXTRACT_WORKER hunk (marker 'never one to obey')
#  - docs/STATUS.md: only my entry 275 (other agents' 259-274 stay unstaged)
# Byte-safe: git --output writes the diff itself (UTF-8 preserved); patch written UTF8-no-BOM.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$dir = 'J:\ShadowZero\bench\agent-2026-12-03'
$enc = New-Object System.Text.UTF8Encoding($false)

# --- ui.rs diff, bytes direct from git ---
git diff -U0 --output="$dir\ui.diff" -- crates/shadowzero-serve/src/ui.rs
if ($LASTEXITCODE -ne 0) { throw 'git diff ui.rs failed' }
$txt = [System.IO.File]::ReadAllText("$dir\ui.diff", $enc)
$lines = $txt -split "`r?`n"
$out = New-Object System.Collections.Generic.List[string]
$fileHdr = $null; $hdr = New-Object System.Collections.Generic.List[string]
$hunks = New-Object System.Collections.Generic.List[object]; $cur = $null
foreach ($ln in $lines) {
    if ($ln -match '^diff --git ') { $fileHdr = $ln; $hdr = New-Object System.Collections.Generic.List[string] }
    elseif ($ln -match '^(index |--- |\+\+\+ )') { $hdr.Add($ln) }
    elseif ($ln -match '^@@') { $cur = New-Object System.Collections.Generic.List[string]; $cur.Add($ln); $hunks.Add($cur) }
    elseif ($null -ne $cur) { $cur.Add($ln) }
}
$kept = 0
foreach ($h in $hunks) {
    if (($h -join "`n").Contains('never one to obey')) {
        $out.Add($fileHdr); foreach ($x in $hdr) { $out.Add($x) }
        foreach ($x in $h) { $out.Add($x) }
        $kept++
    }
}
Write-Host "ui.rs hunks kept: $kept of $($hunks.Count)"
if ($kept -ne 1) { throw "expected exactly 1 ui.rs hunk with my marker, got $kept" }

# --- STATUS.md: craft a hunk adding blank + my entry after HEAD's last line (2176) ---
$diskLines = [System.IO.File]::ReadAllLines('docs\STATUS.md', $enc)
$myEntry = ($diskLines | Where-Object { $_.StartsWith('- **2026-12-03 (275)') })
if ($myEntry.Count -ne 1) { throw "expected 1 entry-275 line on disk, got $($myEntry.Count)" }
$headCount = (git show HEAD:docs/STATUS.md | Measure-Object -Line).Lines
Write-Host "HEAD STATUS.md lines (Measure): $headCount; disk lines: $($diskLines.Length)"
$out.Add('diff --git a/docs/STATUS.md b/docs/STATUS.md')
$out.Add('--- a/docs/STATUS.md')
$out.Add('+++ b/docs/STATUS.md')
$out.Add("@@ -2176,0 +2177,2 @@")
$out.Add('+')
$out.Add('+' + $myEntry[0])

$patch = "$dir\my_hunks.patch"
[System.IO.File]::WriteAllText($patch, ($out -join "`r`n") + "`r`n", $enc)
Write-Host "patch written: $patch ($($out.Count) lines)"

git apply --cached --unidiff-zero $patch
if ($LASTEXITCODE -ne 0) { throw 'git apply --cached FAILED' }
Write-Host '--- staged (index vs HEAD) ---'
git diff --cached --stat
