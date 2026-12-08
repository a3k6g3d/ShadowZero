$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
# HEAD STATUS blob raw bytes via cmd redirect (encoding-safe)
cmd /c "git show HEAD:docs/STATUS.md > %TEMP%\head_status283.txt" | Out-Null
$b = [IO.File]::ReadAllBytes("$env:TEMP\head_status283.txt")
$crc = ($b | Where-Object { $_ -eq 13 }).Count
Write-Host "HEAD STATUS bytes:" $b.Length "CR:" $crc
$txt = [Text.Encoding]::UTF8.GetString($b)
$lines = $txt -split "`n"
# last element is empty if file ends with newline
$n = $lines.Count
if ($lines[$n-1] -eq '') { $n = $n - 1 }
Write-Host "HEAD STATUS lines:" $n
Write-Host "last line:" $lines[$n-1].Substring(0, [Math]::Min(60, $lines[$n-1].Length))
# entry lines
$entry = [IO.File]::ReadAllBytes("J:\ShadowZero\bench\agent-2026-12-03\entry283.txt")
Write-Host "entry bytes:" $entry.Length "CR:" ($entry | Where-Object { $_ -eq 13 }).Count
$elines = [Text.Encoding]::UTF8.GetString($entry) -split "`n"
# drop trailing empty if entry ends with newline
$ecount = $elines.Count
if ($elines[$ecount-1] -eq '') { $ecount = $ecount - 1 }
Write-Host "entry lines:" $ecount
# STATUS pure-add hunk
$sb = New-Object Text.StringBuilder
[void]$sb.AppendLine('diff --git a/docs/STATUS.md b/docs/STATUS.md')
[void]$sb.AppendLine('--- a/docs/STATUS.md')
[void]$sb.AppendLine('+++ b/docs/STATUS.md')
[void]$sb.AppendLine(("@@ -$n,0 +$($n+1),$ecount @@"))
foreach ($l in $elines[0..($ecount-1)]) { [void]$sb.AppendLine('+' + $l) }
# forward.rs: append the raw diff (already valid, 0 CR)
$fr = [IO.File]::ReadAllText("$env:TEMP\f283_raw.diff", [Text.Encoding]::UTF8)
$sb.Append($fr) | Out-Null
$patch = $sb.ToString()
[IO.File]::WriteAllText("J:\ShadowZero\bench\agent-2026-12-03\p283.patch", $patch.Replace("`r`n", "`n"), (New-Object Text.UTF8Encoding($false)))
$p = [IO.File]::ReadAllBytes("J:\ShadowZero\bench\agent-2026-12-03\p283.patch")
Write-Host "patch bytes:" $p.Length "CR:" ($p | Where-Object { $_ -eq 13 }).Count
Write-Host "non-ASCII:" ($p | Where-Object { $_ -gt 127 -and $_ -ne 226 -and $_ -ne 128 -and $_ -ne 146 }).Count
git apply --cached --unidiff-zero J:\ShadowZero\bench\agent-2026-12-03\p283.patch
if ($LASTEXITCODE -ne 0) { Write-Host 'APPLY FAILED'; exit 1 }
Write-Host 'APPLY OK'
# verify staged
cmd /c "git show :docs/STATUS.md > %TEMP%\staged_status283.txt" | Out-Null
$s = [IO.File]::ReadAllBytes("$env:TEMP\staged_status283.txt")
$sl = ([Text.Encoding]::UTF8.GetString($s) -split "`n")
Write-Host "staged STATUS bytes:" $s.Length "CR:" ($s | Where-Object { $_ -eq 13 }).Count "lines:" ($sl.Count - 1)
Write-Host "staged tail:" $sl[($sl.Count-3)..($sl.Count-1)] | Select-Object -First 2
cmd /c "git show :crates/shadowzero-model/src/forward.rs > %TEMP%\staged_fwd283.txt" | Out-Null
$f = [IO.File]::ReadAllBytes("$env:TEMP\staged_fwd283.txt")
$fl = ([Text.Encoding]::UTF8.GetString($f) -split "`n")
Write-Host "staged forward.rs bytes:" $f.Length "CR:" ($f | Where-Object { $_ -eq 13 }).Count "lines:" ($fl.Count - 1)
$hits = ($fl | Select-String 'PLE_CACHE_ROWS|PLE_STATS|PLE_DECODE_PAR' | Measure-Object).Count
Write-Host "staged forward markers found:" $hits
