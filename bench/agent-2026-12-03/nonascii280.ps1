# Find every non-ASCII byte in the built patch and in my three payload sources.
$ErrorActionPreference = 'Stop'
Set-Location J:\ShadowZero
function Report([string]$path) {
  $b = [IO.File]::ReadAllBytes($path)
  $runs = @()
  $i = 0
  while ($i -lt $b.Length) {
    if ($b[$i] -gt 127) {
      $j = $i; while ($j -lt $b.Length -and $b[$j] -gt 127) { $j++ }
      $runs += ("offset {0}: {1}" -f $i, (($b[$i..($j-1)] | ForEach-Object { $_.ToString('X2') }) -join ' '))
      $i = $j
    } else { $i++ }
  }
  Write-Host ("{0}: {1} non-ASCII runs" -f $path, $runs.Count)
  foreach ($r in ($runs | Select-Object -First 12)) { Write-Host "  $r" }
}
Report 'bench\agent-2026-12-03\p280_all.patch'
Report 'bench\agent-2026-12-03\entry280.txt'
# the USAGE row alone
$wt = [Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes('docs\USAGE.md')) -split "`n"
$row = ($wt | Where-Object { $_ -match 'SHADOWZERO_MICROCOMPACT' } | Select-Object -First 1)
Report2 = $null
$tmp = 'bench\agent-2026-12-03\usagerow280.txt'
[IO.File]::WriteAllText($tmp, $row, (New-Object System.Text.UTF8Encoding($false)))
Report $tmp
