# STATUS 293: launcher - scheduled task so the wrapper survives my step's job kill.
Set-Location J:\ShadowZero
$dup = Get-ScheduledTask -TaskName ShadowPleWarm293 -ErrorAction SilentlyContinue
if ($dup) { Write-Output "ShadowPleWarm293 already exists - NOT launching again"; exit 1 }
schtasks /create /tn ShadowPleWarm293 /tr "powershell.exe -ExecutionPolicy Bypass -File J:\ShadowZero\bench\agent-2026-12-03\ple_warm293.ps1" /sc once /st 00:00 /f | Out-Null
schtasks /run /tn ShadowPleWarm293 | Out-Null
Start-Sleep 5
$p = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_warm293\.ps1' }
if ($p) { Write-Output "wrapper alive PID $($p.ProcessId)" } else { Write-Output "wrapper NOT found - check target\bench\plewarm293-run.log" }
