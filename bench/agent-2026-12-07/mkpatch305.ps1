# STATUS 305 pure-add patch against HEAD blob (guard: anchor text, not fixed counts).
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
$bin = 'bench\agent-2026-12-07\status_head_05.bin'
cmd /c "git show HEAD:docs/STATUS.md > $bin" | Out-Null
$txt = [IO.File]::ReadAllText($bin)
if ($txt -match "`r") { throw 'HEAD blob has CR' }
$lines = (Get-Content $bin).Count
if ($txt.TrimEnd("`n") -notmatch 'Open: rebuild 8081 to make steering live') { throw 'anchor missing at end of HEAD blob' }
$entry = [IO.File]::ReadAllText('bench\agent-2026-12-07\entry305.txt')
if ($entry -match "`r") { throw 'entry has CR' }
$entry = $entry.TrimEnd("`n")
# entry is 1 logical line wrapped? -> count real newlines
$add = ($entry -split "`n").Count
$patch = "diff --git a/docs/STATUS.md b/docs/STATUS.md`n--- a/docs/STATUS.md`n+++ b/docs/STATUS.md`n@@ -$lines,0 +$($lines+1),$add @@`n"
foreach ($l in ($entry -split "`n")) { $patch += "+$l`n" }
[IO.File]::WriteAllText('bench\agent-2026-12-07\patch305.raw', $patch)
$chk = [IO.File]::ReadAllText('bench\agent-2026-12-07\patch305.raw')
if ($chk -match "`r") { throw 'patch has CR' }
Write-Host "total=$lines add=$add patch bytes=$($chk.Length)"
