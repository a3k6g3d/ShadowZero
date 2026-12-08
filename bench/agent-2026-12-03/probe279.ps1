# Probe: classify every hunk of the engine.rs -U0 diff as mine (task 2 fold merge) or not,
# by marker text, and print the first added lines of the UNMATCHED ones so I can confirm they
# belong to other agents (auto-profile / grammar / etc).
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$dir = 'J:\ShadowZero\bench\agent-2026-12-03'
$enc = New-Object System.Text.UTF8Encoding($false)
$markers = @(
    'STATUS 279', 'merge_out', 'SHADOWZERO_FOLD_MERGE', 'fold_merge_generate',
    'MERGE_INSTRUCT', 'fold_groups', 'hash_at_covered', 'covered_bullets',
    'carry_note', 'encode_fit', 'merge_off_slot', 'None, &mut None, &mut |m, _|',
    'Carried summary', 'merge: None,', 'prior: Option', 'too_many_arguments',
    'fold merge', 'Earlier conversation summary', 'prefix.merge'
)

$txt = [System.IO.File]::ReadAllText("$dir\eng279.diff", $enc)
if ($txt.Contains([char]13)) { throw 'engine diff carries CR bytes' }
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

$mineN = 0; $notN = 0
foreach ($h in $hunks) {
    $body = ($h.body -join "`n")
    $hit = @()
    foreach ($m in $markers) { if ($body.Contains($m)) { $hit += $m } }
    if ($hit.Count -gt 0) {
        $mineN++
        Write-Host ("MINE  new{0,5}  [{1}]" -f $h.new, ($hit -join ','))
    }
    else {
        $notN++
        $adds = @($h.body | Where-Object { $_.StartsWith('+') } | Select-Object -First 2)
        $dels = @($h.body | Where-Object { $_.StartsWith('-') } | Select-Object -First 1)
        Write-Host ("other new{0,5}  +{1} -{2} | {3} | {4}" -f $h.new, $adds.Count, $dels.Count, ($adds -join ' ~ '), ($dels -join ''))
    }
}
Write-Host "=== mine $mineN  other $notN  total $($hunks.Count) ==="
