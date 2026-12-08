Set-Location J:\ShadowZero
$w = "J:\ShadowZero\bench\agent-2026-12-03\ple_hot296.ps1"
schtasks /create /tn ShadowPleHot296 /tr "powershell.exe -ExecutionPolicy Bypass -File $w" /sc once /st 00:00 /f | Out-String | Write-Host
schtasks /run /tn ShadowPleHot296 | Out-String | Write-Host
Start-Sleep 8
$mine = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File .*ple_hot296\.ps1' }
if ($mine) { Write-Host "wrapper PID $($mine.ProcessId) alive" } else { Write-Host "NO wrapper process found" }
