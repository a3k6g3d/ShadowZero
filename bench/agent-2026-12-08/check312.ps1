$r = (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8081/v1/status -TimeoutSec 20).Content
$j = $r | ConvertFrom-Json
'state=' + $j.state + ' busy=' + $j.busy + ' decode=' + $j.decode_tps
'availRAM=' + $j.available_ram_gib + ' tier=' + $j.ram_tier_gib
$free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
'FreePhysGiB=' + [math]::Round($free, 1)
Get-Process shadowzero, shadowzero-ui -ErrorAction SilentlyContinue | Select-Object Id, StartTime | Format-Table -AutoSize | Out-String
git -C J:\ShadowZero log --oneline -1
git -C J:\ShadowZero rev-list --count origin/main..HEAD
