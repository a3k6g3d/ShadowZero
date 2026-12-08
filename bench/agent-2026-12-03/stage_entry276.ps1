# Stage ONLY Shadow's own changes for STATUS 276 (parallel read-only tool calls):
#  - ui.rs: exactly my 7 hunks (new-start lines 1655,2725,5938,5977,5998,7709,8195)
#  - tools/test_ui_logic.js: the whole file (my harness fixes + 2 new tests; the file
#    also carries other agents' stale-test updates entangled line-by-line with mine)
#  - docs/STATUS.md: crafted hunk adding blank + entry 276 after HEAD's last line (2178)
# LF-only patch (last time a CRLF patch made CRLF index blobs).
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$dir = 'J:\ShadowZero\bench\agent-2026-12-03'
$enc = New-Object System.Text.UTF8Encoding($false)
$want = @(1655, 2725, 5938, 5977, 5998, 7709, 8195)

$out = New-Object System.Collections.Generic.List[string]

# --- ui.rs: pick my hunks by their new-start line number ---
git diff -U0 --output="$dir\ui276.diff" -- crates/shadowzero-serve/src/ui.rs
if ($LASTEXITCODE -ne 0) { throw 'git diff ui.rs failed' }
$txt = [System.IO.File]::ReadAllText("$dir\ui276.diff", $enc)
if ($txt.Contains([char]13)) { throw 'ui276.diff carries CR bytes' }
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
$kept = 0
foreach ($h in $hunks) {
    if ($want -contains $h.new) {
        $out.Add($h.hdr[0]); foreach ($x in $h.hdr[1..($h.hdr.Count-1)]) { $out.Add($x) }
        foreach ($x in $h.body) { $out.Add($x) }
        $kept++
    }
}
Write-Host "ui.rs hunks kept: $kept of $($hunks.Count) (want 7)"
if ($kept -ne 7) { throw "expected 7 ui.rs hunks, got $kept" }

# --- tools/test_ui_logic.js: whole file ---
git diff -U0 --output="$dir\harness276b.diff" -- tools/test_ui_logic.js
if ($LASTEXITCODE -ne 0) { throw 'git diff harness failed' }
$htxt = [System.IO.File]::ReadAllText("$dir\harness276b.diff", $enc)
if ($htxt.Contains([char]13)) { throw 'harness diff carries CR bytes' }
$hlen = $htxt.Length
if ($htxt.EndsWith("`n")) { $hlen -= 1 }
foreach ($ln in ($htxt.Substring(0, $hlen) -split "`n")) { $out.Add($ln) }

# --- STATUS.md: blank + entry 276 after HEAD's last line (2178 lines, last = entry 275) ---
$headLines = git show HEAD:docs/STATUS.md
Write-Host "HEAD STATUS.md lines: $($headLines.Count); last starts: $($headLines[-1].Substring(0,40))"
if ($headLines[-1].StartsWith('- **2026-12-03 (275)')) { } else { throw 'HEAD STATUS.md does not end with entry 275' }
$entry = [System.IO.File]::ReadAllText("$dir\entry276.txt", $enc).TrimEnd("`r", "`n")
if ($entry.Contains([char]13) -or $entry.Contains("`n")) { throw 'entry276.txt is not one single line' }
$out.Add('diff --git a/docs/STATUS.md b/docs/STATUS.md')
$out.Add('--- a/docs/STATUS.md')
$out.Add('+++ b/docs/STATUS.md')
$out.Add("@@ -2178,0 +2179,2 @@")
$out.Add('+')
$out.Add('+' + $entry)

$patch = "$dir\my_hunks276.patch"
[System.IO.File]::WriteAllText($patch, (($out -join "`n") + "`n"), $enc)
Write-Host "patch written: $patch ($($out.Count) lines, LF only)"

git apply --cached --unidiff-zero --recount --ignore-whitespace --whitespace=nowarn $patch
if ($LASTEXITCODE -ne 0) { throw 'git apply --cached FAILED' }
Write-Host '--- staged (index vs HEAD) ---'
git diff --cached --stat
