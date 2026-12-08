# Build an LF-only staged patch for STATUS 282 (pure add at HEAD blob end) + the forward.rs PLE-DECODE-PAR flip hunk.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero

# HEAD STATUS blob raw (cmd redirect keeps bytes)
cmd /c "git show HEAD:docs/STATUS.md > %TEMP%\head_status282.txt" | Out-Null
$head = [IO.File]::ReadAllText("$env:TEMP\head_status282.txt", [Text.Encoding]::UTF8)
if ($head.Contains("`r")) { throw "HEAD STATUS blob has CR" }
$head_lines = $head -split "`n"
# last element is '' because blob ends with newline
$n = $head_lines.Count - 1
Write-Host "HEAD STATUS raw lines: $n ; last: $($head_lines[$n-1].Substring(0,80))"

# my entry, LF, pure ASCII
$entry = [IO.File]::ReadAllText("bench\agent-2026-12-03\entry282.txt", [Text.Encoding]::UTF8)
if ($entry.Contains("`r")) { throw "entry has CR" }
foreach ($ch in $entry.ToCharArray()) { if ([int]$ch -gt 127) { throw "entry non-ASCII: $([int]$ch)" } }
$entry_lines = $entry.TrimEnd("`n") -split "`n"
Write-Host "entry lines: $($entry_lines.Count) (first blank: [$($entry_lines[0])])"

# forward.rs hunk: from the git diff, LF-only, keep from the @@ line on
cmd /c "git diff -- crates/shadowzero-model/src/forward.rs > %TEMP%\f282c.diff" | Out-Null
$d = [IO.File]::ReadAllText("$env:TEMP\f282c.diff", [Text.Encoding]::UTF8)
if ($d.Contains("`r")) { $d = $d -replace "`r", "" }
$dl = $d -split "`n"
$i = 0; while ($dl[$i] -notmatch '^@@') { $i++ }
Write-Host "forward hunk header: $($dl[$i])"
# recount: '-' lines before the header's new count must match; count content lines after header
$old = 0; $new = 0
foreach ($l in $dl[($i+1)..($dl.Count-1)]) {
    if ($l -match '^@@|^diff |^index |^--- |^\+\+\+ ') { break }
    if ($l.StartsWith('-')) { $old++ } elseif ($l.StartsWith('+')) { $new++ } elseif ($l.StartsWith(' ')) { $old++; $new++ }
}
$parts = ($dl[$i] -split ' ')[1] -split ','
$hdr_old = [int]$parts[1]
$parts2 = ($dl[$i] -split ' ')[2] -split ','
$hdr_new = [int]$parts2[1]
if ($old -ne $hdr_old -or $new -ne $hdr_new) { throw "hunk counts wrong: counted $old/$new header $hdr_old/$hdr_new" }
Write-Host "hunk counts verified: old $old new $new"

$patch = @()
$patch += "--- a/docs/STATUS.md"
$patch += "+++ b/docs/STATUS.md"
$patch += "@@ -$n,0 +$($n+1),$($entry_lines.Count) @@"
foreach ($l in $entry_lines) { $patch += "+$l" }
$patch += "--- a/crates/shadowzero-model/src/forward.rs"
$patch += "+++ b/crates/shadowzero-model/src/forward.rs"
foreach ($l in $dl[$i..($dl.Count-1)]) {
    if ($l -match '^(diff |index )') { break }
    $patch += $l
}
$text = ($patch -join "`n") + "`n"
foreach ($ch in $text.ToCharArray()) { if ([int]$ch -gt 127 -and [int]$ch -ne 0x200B) { throw "patch non-ASCII: $([int]$ch)" } }
[IO.File]::WriteAllText("bench\agent-2026-12-03\p282.patch", $text, [Text.Encoding]::ASCII)
Write-Host "patch bytes: $((Get-Item bench\agent-2026-12-03\p282.patch).Length) lines: $($patch.Count)"
