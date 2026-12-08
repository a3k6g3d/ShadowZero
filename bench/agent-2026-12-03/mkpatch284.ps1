# STATUS 284 + forward.rs cap-flip -> pure-LF ASCII patch for git apply --cached --unidiff-zero
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$tmp = $env:TEMP
cmd /c "git show HEAD:docs/STATUS.md > $tmp\head_status284.txt"
$s = [IO.File]::ReadAllText("$tmp\head_status284.txt")
if ($s.Contains("`r")) { throw "HEAD STATUS has CR" }
$lines = ([IO.File]::ReadAllLines("$tmp\head_status284.txt")).Length
Write-Host "HEAD STATUS lines: $lines"
$entry = [IO.File]::ReadAllText("J:\ShadowZero\bench\agent-2026-12-03\entry284.txt")
if ($entry.Contains("`r")) { throw "entry284 has CR" }
$entryLines = ([IO.File]::ReadAllLines("J:\ShadowZero\bench\agent-2026-12-03\entry284.txt")).Length
Write-Host "entry284 lines: $entryLines"
# forward.rs raw diff (LF via cmd /c redirect)
cmd /c "git diff HEAD -- crates/shadowzero-model/src/forward.rs > $tmp\f284.diff"
$f = [IO.File]::ReadAllText("$tmp\f284.diff")
if ($f.Contains("`r")) { throw "f284.diff has CR" }
$fhunks = ([regex]::Matches($f, '(?m)^@@ ')).Count
Write-Host "forward diff hunks: $fhunks bytes: $($f.Length)"
if ($fhunks -ne 1) { throw "expected exactly 1 forward hunk, got $fhunks" }
# keep the forward.rs file header lines (diff --git / --- / +++) and its hunks
$idx = $f.IndexOf('--- ')
$fbody = ($f.Substring(0, $idx) -replace '(?m)^diff --git[^\r\n]*\r?\n', '') + $f.Substring($idx)
# STATUS pure-add hunk: after last line
$add = ($entryLines + 1)  # blank + entry lines? entry284 starts with blank line already
$entryTrimLines = ([IO.File]::ReadAllLines("J:\ShadowZero\bench\agent-2026-12-03\entry284.txt")).Length
$hunk = "@@ -$lines,0 +$($lines+1),$entryTrimLines @@`n"
foreach ($l in [IO.File]::ReadAllLines("J:\ShadowZero\bench\agent-2026-12-03\entry284.txt")) { $hunk += "+" + $l + "`n" }
$out = "diff --git a/docs/STATUS.md b/docs/STATUS.md`n--- a/docs/STATUS.md`n+++ b/docs/STATUS.md`n" + $hunk + $fbody
# non-ASCII check: only U+200B allowed
$bad = ($out.ToCharArray() | Where-Object { [int]$_ -gt 127 -and [int]$_ -ne 0x200B })
if ($bad.Count -gt 0) { throw "non-ASCII chars: $(($bad | ForEach-Object { [int]$_ }) -join ',')" }
[IO.File]::WriteAllText("J:\ShadowZero\bench\agent-2026-12-03\p284.patch", $out)
Write-Host "p284.patch written: $($out.Length) bytes"
