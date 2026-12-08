# Launch the tail-12 GiB pre-touch clean re-run as a scheduled task (Start-Process children die with my step job).
Set-Location J:\ShadowZero
schtasks /create /tn "ShadowPleWarmTail294" /tr "powershell.exe -ExecutionPolicy Bypass -File J:\ShadowZero\bench\agent-2026-12-03\ple_warmtail294.ps1" /sc once /st 00:00 /f | Out-Null
schtasks /run /tn "ShadowPleWarmTail294"
Start-Sleep 5
$w = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_warmtail294\.ps1' }
if ($w) { "wrapper PID $($w.ProcessId) alive" } else { "wrapper NOT found" }
