# STATUS 280 patch, v2: read the raw diff bytes (bench\agent-2026-12-03\eng280.diff, written by
# cmd redirect - no console-codepage decoding), keep my 4 hunks, and turn hunk A (fn
# cleared_tool_output) into a PURE ADD: the diff's -/+ pair on the "Clean assistant prose" doc
# comment is ANOTHER AGENT's ZWSP edit (HEAD 2197 plain, worktree 2251 has E2 80 8B) - not mine.
# USAGE + STATUS are pure-adds. LF only, no BOM. Report mode prints; -Apply stages on a clean index.
param([switch]$Apply)
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$dir = 'J:\ShadowZero\bench\agent-2026-12-03'
$enc = New-Object System.Text.UTF8Encoding($false)

$raw = [IO.File]::ReadAllBytes("$dir\eng280.diff")
foreach ($x in $raw) { if ($x -eq 13) { throw 'raw diff carries CR' } }
$txt = $enc.GetString($raw)
if ($txt.Contains([char]0xFFFD)) { throw 'raw diff did not decode as UTF-8' }
$lines = $txt -split "`n"
$hunks = New-Object System.Collections.Generic.List[object]
$cur = $null
foreach ($ln in $lines) {
  if ($ln -match '^@@ -(\d+)(?:,\d+)? \+(\d+)') {
    if ($cur) { $hunks.Add($cur) }
    $cur = [pscustomobject]@{ Old = [int]$Matches[1]; New = [int]$Matches[3]; Body = (New-Object System.Collections.Generic.List[string]) }
  } elseif ($cur) { $cur.Body.Add($ln) }
}
if ($cur) { $hunks.Add($cur) }
Write-Host "engine hunks: $($hunks.Count)"

$eng = New-Object System.Collections.Generic.List[string]
$eng.Add('diff --git a/crates/shadowzero-serve/src/engine.rs b/crates/shadowzero-serve/src/engine.rs')
$eng.Add('--- a/crates/shadowzero-serve/src/engine.rs')
$eng.Add('+++ b/crates/shadowzero-serve/src/engine.rs')
$kept = 0
foreach ($h in $hunks) {
  $added = ($h.Body | Where-Object { $_ -match '^\+' }) -join "`n"
  if (-not ($added -match 'cleared_tool_output' -or $added -match 'MICROCOMPACT' -or $added -match 'compacted_turns\)\);' -or $added -match 'fit_context_microcompact_clears')) { continue }
  $kept++
  if ($added -match 'cleared_tool_output' -and -not ($added -match 'MICROCOMPACT')) {
    # hunk A: drop the doc-comment -/+ pair (other agent's ZWSP edit), keep only my 16 added lines
    $body = @($h.Body | Where-Object { $_ -notmatch '^-/// Clean assistant prose' -and $_ -notmatch '^\+/// Clean assistant prose' })
    $ins = @($body | Where-Object { $_ -match '^\+' }).Count
    if ($ins -ne 16) { throw "hunk A expects 16 added lines, got $ins" }
    $eng.Add("@@ -$($h.Old - 1),0 +$($h.New),$ins @@")
    foreach ($b in $body) { $eng.Add($b) }
    Write-Host "KEEP A (pure add) old $($h.Old - 1) new $($h.New) +$ins"
  } else {
    $ctx = @($h.Body | Where-Object { $_ -match '^ ' }).Count
    $del = @($h.Body | Where-Object { $_ -match '^-' }).Count
    $ins = @($h.Body | Where-Object { $_ -match '^\+' }).Count
    $eng.Add("@@ -$($h.Old)," + ($del + $ctx) + " +$($h.New)," + ($ins + $ctx) + " @@")
    foreach ($b in $h.Body) { $eng.Add($b) }
    Write-Host ("KEEP old {0} new {1} -{2} +{3} ctx {4}" -f $h.Old, $h.New, $del, $ins, $ctx)
  }
}
if ($kept -ne 4) { throw "expected 4 engine hunks, kept $kept" }

# USAGE: pure-add of my MICROCOMPACT row after HEAD's FOLD_MERGE row (HEAD line 154)
$uh = @(git show HEAD:docs/USAGE.md)
if (-not $uh[153].StartsWith('| `SHADOWZERO_FOLD_MERGE=1`')) { throw "HEAD USAGE.md line 154 is not the FOLD_MERGE row: $($uh[153].Substring(0,40))" }
$uwork = @(Get-Content docs\USAGE.md)
$row = ($uwork | Where-Object { $_ -match 'SHADOWZERO_MICROCOMPACT' } | Select-Object -First 1)
if (-not ($row.StartsWith('| `SHADOWZERO_MICROCOMPACT=1`') -and $row.EndsWith('|'))) { throw 'bad MICROCOMPACT row' }
foreach ($ch in $row.ToCharArray()) { if ([int]$ch -gt 127) { throw 'USAGE row carries non-ASCII' } }
$eng.Add('diff --git a/docs/USAGE.md b/docs/USAGE.md')
$eng.Add('--- a/docs/USAGE.md')
$eng.Add('+++ b/docs/USAGE.md')
$eng.Add('@@ -154,0 +155 @@')
$eng.Add('+' + $row)
Write-Host "USAGE row: $($row.Length) chars (pure-add after HEAD 154)"

# STATUS: pure-add blank + entry after HEAD's last line (the 279 entry)
$headLines = @(git show HEAD:docs/STATUS.md)
if (-not $headLines[-1].StartsWith('- **2026-12-03 (279)')) { throw "HEAD STATUS.md does not end with entry 279: $($headLines[-1].Substring(0,30))" }
$entry = [IO.File]::ReadAllText("$dir\entry280.txt", $enc).TrimEnd("`r", "`n")
if ($entry.Contains([char]13) -or $entry.Contains("`n")) { throw 'entry280.txt is not one single line' }
foreach ($ch in $entry.ToCharArray()) { if ([int]$ch -gt 127) { throw 'entry carries non-ASCII' } }
$eng.Add('diff --git a/docs/STATUS.md b/docs/STATUS.md')
$eng.Add('--- a/docs/STATUS.md')
$eng.Add('+++ b/docs/STATUS.md')
$eng.Add("@@ -$($headLines.Count),0 +$($headLines.Count + 1),2 @@")
$eng.Add('+')
$eng.Add('+' + $entry)
Write-Host "HEAD STATUS lines: $($headLines.Count); entry: $($entry.Length) chars"

$patch = "$dir\p280_v2.patch"
$all = (($eng -join "`n") + "`n")
# Only U+200B (the zero-width space in tool/im markers, present in HEAD too) may be non-ASCII.
$bad = ($all.ToCharArray() | Where-Object { ([int]$_ -gt 127) -and ($_ -ne [char]0x200B) })
if ($bad.Count -gt 0) { throw ("patch carries non-ASCII beyond ZWSP: " + (($bad | Select-Object -First 5 | ForEach-Object { '{0:X4}' -f [int]$_ }) -join ' ')) }
Write-Host ("ZWSP chars in patch: " + ($all.ToCharArray() | Where-Object { $_ -eq [char]0x200B }).Count)
[IO.File]::WriteAllText($patch, $all, $enc)
Write-Host "patch: $patch ($($eng.Count) lines, LF only, pure ASCII)"

if ($Apply) {
  if (git diff --cached --name-only) { throw 'index not clean before apply' }
  git apply --cached --unidiff-zero --recount --ignore-whitespace --whitespace=nowarn $patch
  if ($LASTEXITCODE -ne 0) { throw 'git apply --cached FAILED' }
  git diff --cached --stat
  $staged = @(git diff --cached --name-only)
  if ($staged.Count -ne 3) { throw "expected 3 staged files, got: $staged" }
  $scount = @(git show :docs/STATUS.md).Count
  if ($scount -ne ($headLines.Count + 2)) { throw "staged STATUS.md $scount lines, expected $($headLines.Count + 2)" }
  $seng = @(git show :crates/shadowzero-serve/src/engine.rs)
  if ($seng.Count -ne 5051 + 16 + 42 + 0 + 99) { throw "staged engine.rs $($seng.Count) lines, expected $((5051 + 16 + 42 + 99))" }
  git ls-files --eol docs/STATUS.md docs/USAGE.md crates/shadowzero-serve/src/engine.rs
}
