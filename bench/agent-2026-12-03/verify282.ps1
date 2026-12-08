# Verify the staged blobs for STATUS 282 + forward.rs flip before committing.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero

cmd /c "git show :docs/STATUS.md > %TEMP%\st_status282.txt" | Out-Null
$s = [IO.File]::ReadAllText("$env:TEMP\st_status282.txt", [Text.Encoding]::UTF8)
$sl = $s -split "`n"
Write-Host "staged STATUS lines: $($sl.Count - 1) CR: $($s.Contains(""r""))"
Write-Host "last line: $($sl[$sl.Count - 2].Substring(0, 80))"
Write-Host "has 282: $($s.Contains('(282):')) ; has 281: $($s.Contains('(281):')) ; has other-agent 278 marker: $($s.Contains('(278):'))"

cmd /c "git show :crates/shadowzero-model/src/forward.rs > %TEMP%\st_fwd282.txt" | Out-Null
$f = [IO.File]::ReadAllText("$env:TEMP\st_fwd282.txt", [Text.Encoding]::UTF8)
$fl = $f -split "`n"
Write-Host "staged forward.rs lines: $($fl.Count - 1) CR: $($f.Contains(""r""))"
$hit = ($fl | Select-String -Pattern 'PLE_DECODE_PAR' | ForEach-Object { "$($_.LineNumber): $($_.Line.Trim())" }) -join ' | '
Write-Host "DECODE_PAR lines: $hit"
Write-Host "old one-line serial collect still present: $($f.Contains('let decoded: Vec<Vec<f32>> = missing.iter().zip(&bufs)'))"
