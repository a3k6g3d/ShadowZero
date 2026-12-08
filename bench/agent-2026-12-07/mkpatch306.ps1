# STATUS 306 pure-add patch against HEAD blob (guards on anchor text, not fixed counts).
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$bin = 'bench\agent-2026-12-07\status_head_06.bin'
cmd /c "git show HEAD:docs/STATUS.md > $bin" | Out-Null
$txt = [IO.File]::ReadAllText($bin)
if ($txt -match "`r") { throw 'HEAD blob has CR' }
$lines = (Get-Content $bin).Count
if ($txt.TrimEnd("`n") -notmatch 'no latency numbers phone-vs-PC') { throw 'anchor missing at end of HEAD blob' }
if ($txt -notmatch '\(305\):') { throw 'entry 305 missing' }
$entry = [IO.File]::ReadAllText('bench\agent-2026-12-07\entry306.txt')
if ($entry -match "`r") { throw 'entry has CR' }
$entry = $entry.TrimEnd("`n")
if ($entry -notmatch '\(306\):') { throw 'entry 306 malformed' }
$add = ($entry -split "`n").Count
$patch = "diff --git a/docs/STATUS.md b/docs/STATUS.md`n--- a/docs/STATUS.md`n+++ b/docs/STATUS.md`n@@ -$lines,0 +$($lines+1),$add @@`n"
foreach ($l in ($entry -split "`n")) { $patch += "+$l`n" }
[IO.File]::WriteAllText('bench\agent-2026-12-07\patch306.raw', $patch)
$chk = [IO.File]::ReadAllText('bench\agent-2026-12-07\patch306.raw')
if ($chk -match "`r") { throw 'patch has CR' }
Write-Host "total=$lines add=$add patch bytes=$($chk.Length)"
