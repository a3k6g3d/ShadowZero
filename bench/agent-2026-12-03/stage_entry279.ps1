# Stage ONLY Shadow's own changes for STATUS 279 (Pi-style fold merge):
#  - engine.rs: hunks whose body carries my 279 markers, or the 277 fold_files_on
#    block/harvest MOVE (STATUS 277 marker AND fold_files_on/fold_touch/... in the
#    body - the other agents' bare comment moves carry STATUS 277 alone), plus two
#    hand-verified one-liners ('merge: None }', 'carried ||').
#  - docs/USAGE.md: the hunk adding the SHADOWZERO_FOLD_MERGE row
#  - docs/STATUS.md: crafted pure-add hunk (blank + entry 279) after HEAD's last line (277)
# LF-only patch. Run on a CLEAN index. -Apply actually stages; default is report-only.
param([switch]$Apply)
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$dir = 'J:\ShadowZero\bench\agent-2026-12-03'
$enc = New-Object System.Text.UTF8Encoding($false)
$markers = @('STATUS 279','merge_out','SHADOWZERO_FOLD_MERGE','fold_merge_generate','MERGE_INSTRUCT',
             'fold_groups','hash_at_covered','covered_bullets','carry_note','encode_fit',
             'merge_off_slot','None, &mut None, &mut |m, _|','Carried summary','merge: None,',
             'prior: Option','too_many_arguments','fold merge','Earlier conversation summary',
             'prefix.merge','merge: None }','carried ||')
$move277 = @('fold_files_on','fold_touch','fold_read','fold_mod','files_note')

$out = New-Object System.Collections.Generic.List[string]

function Split-Hunks([string]$txt, [string]$label) {
    if ($txt.Contains([char]13)) { throw "$label diff carries CR bytes" }
    $lines = $txt -split "`n"
    $hdr = $null; $cur = $null; $curNew = -1; $curOld = -1
    $hunks = New-Object System.Collections.Generic.List[object]
    foreach ($ln in $lines) {
        if ($ln -match '^@@ -(\d+)(,\d+)? \+(\d+)') {
            if ($null -ne $cur) { $hunks.Add(@{ hdr = $hdr; body = $cur; new = $curNew; old = $curOld }) }
            $curOld = [int]$Matches[1]; $curNew = [int]$Matches[3]
            $cur = New-Object System.Collections.Generic.List[string]
            $cur.Add($ln)
        }
        elseif ($ln -match '^diff --git ') { $hdr = New-Object System.Collections.Generic.List[string]; $hdr.Add($ln) }
        elseif ($null -ne $cur) { $cur.Add($ln) }
        elseif ($null -ne $hdr -and $ln -match '^(index |--- |\+\+\+ )') { $hdr.Add($ln) }
    }
    if ($null -ne $cur) { $hunks.Add(@{ hdr = $hdr; body = $cur; new = $curNew; old = $curOld }) }
    return ,$hunks
}

function Classify([string]$body) {
    foreach ($m in $markers) { if ($body.Contains($m)) { return $m } }
    if ($body.Contains('STATUS 277')) {
        foreach ($m in $move277) { if ($body.Contains($m)) { return "277-move+$m" } }
    }
    return $null
}

$keptE = 0; $totE = 0
foreach ($h in (Split-Hunks ([System.IO.File]::ReadAllText("$dir\eng279.diff", $enc)) 'engine.rs')) {
    $totE++
    $body = ($h.body -join "`n")
    $why = Classify $body
    if ($null -ne $why) {
        Write-Host ("KEEP new {0,5} old {1,5} via [{2}]" -f $h.new, $h.old, $why)
        if ($Apply) { foreach ($x in $h.hdr) { $out.Add($x) }; foreach ($x in $h.body) { $out.Add($x) } }
        $keptE++
    } else {
        $first = ($h.body | Where-Object { $_ -match '^[+-]' } | Select-Object -First 1)
        if ($null -eq $first) { $first = '(context-only)' }
        if ($first.Length -gt 110) { $first = $first.Substring(0,110) }
        Write-Host ("skip new {0,5} old {1,5} | {2}" -f $h.new, $h.old, $first)
    }
}
Write-Host "engine.rs hunks kept: $keptE of $totE"

# --- docs/USAGE.md: hand-crafted pure-add hunk (the diff's FOLD_MERGE hunk is a +2/-1
#     pair because another agent MOVED the FOLD_FILES row; staging it as-is would
#     duplicate that row). HEAD's line 153 is the FOLD_FILES row; my row is the
#     worktree's line 154. ---
$uh = @(git show HEAD:docs/USAGE.md)
if ($uh[152].StartsWith('| `SHADOWZERO_FOLD_FILES=0`')) { } else { throw 'HEAD USAGE.md line 153 is not the FOLD_FILES row' }
$uwork = @(Get-Content docs\USAGE.md)
if ($uwork[152].StartsWith('| `SHADOWZERO_FOLD_FILES=0`')) { } else { throw 'worktree USAGE.md line 153 moved' }
$fmerge = $uwork[153]
if ($fmerge.StartsWith('| `SHADOWZERO_FOLD_MERGE=1`') -and $fmerge.EndsWith('|')) { } else { throw 'worktree USAGE.md line 154 is not the FOLD_MERGE row' }
Write-Host "USAGE.md FOLD_MERGE row: $($fmerge.Length) chars"
if ($Apply) {
    $out.Add('diff --git a/docs/USAGE.md b/docs/USAGE.md')
    $out.Add('--- a/docs/USAGE.md')
    $out.Add('+++ b/docs/USAGE.md')
    $out.Add('@@ -153,0 +154 @@ Defaults are right for normal use; these are for measurement and diagnosis.')
    $out.Add('+' + $fmerge)
}

$headLines = @(git show HEAD:docs/STATUS.md)
if ($headLines[-1].StartsWith('- **2026-12-03 (277)')) { } else { throw 'HEAD STATUS.md does not end with entry 277' }
$entry = [System.IO.File]::ReadAllText("$dir\entry279.txt", $enc).TrimEnd("`r", "`n")
if ($entry.Contains([char]13) -or $entry.Contains("`n")) { throw 'entry279.txt is not one single line' }
Write-Host "HEAD STATUS.md lines: $($headLines.Count); entry length: $($entry.Length)"
if ($Apply) {
    $out.Add('diff --git a/docs/STATUS.md b/docs/STATUS.md')
    $out.Add('--- a/docs/STATUS.md')
    $out.Add('+++ b/docs/STATUS.md')
    $out.Add("@@ -$($headLines.Count),0 +$($headLines.Count + 1),2 @@")
    $out.Add('+')
    $out.Add('+' + $entry)

    if (git diff --cached --name-only) { throw 'index not clean before apply' }
    $patch = "$dir\my_hunks279.patch"
    [System.IO.File]::WriteAllText($patch, (($out -join "`n") + "`n"), $enc)
    Write-Host "patch written: $patch ($($out.Count) lines, LF only)"
    git apply --cached --unidiff-zero --recount --ignore-whitespace --whitespace=nowarn $patch
    if ($LASTEXITCODE -ne 0) { throw 'git apply --cached FAILED' }
    Write-Host '--- staged (index vs HEAD) ---'
    git diff --cached --stat
    $staged = @(git diff --cached --name-only)
    if ($staged.Count -ne 3) { throw "expected 3 staged files, got: $staged" }
    foreach ($p in @('docs/STATUS.md','docs/USAGE.md','crates/shadowzero-serve/src/engine.rs')) {
        if ($staged -notcontains $p) { throw "missing staged: $p" }
    }
    $scount = @(git show :docs/STATUS.md).Count
    $want = $headLines.Count + 2
    if ($scount -ne $want) { throw "staged STATUS.md has $scount lines, expected $want" }
    Write-Host "staged STATUS.md lines: $scount (HEAD $($headLines.Count) + 2)"
    git ls-files --eol docs/STATUS.md docs/USAGE.md crates/shadowzero-serve/src/engine.rs
}
