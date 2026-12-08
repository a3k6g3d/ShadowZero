schtasks /delete /tn ShadowPleAb282 /f | Out-Null
schtasks /create /tn ShadowPleProbe283 /tr "powershell.exe -ExecutionPolicy Bypass -File J:\ShadowZero\bench\agent-2026-12-03\ple_probe283.ps1" /sc once /st 00:00 /f | Out-Null
schtasks /run /tn ShadowPleProbe283
Start-Sleep 8
$p = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'ple_probe283\.ps1' }
if ($p) { "probe task ALIVE PID $($p.ProcessId)" } else { "probe task NOT running" }
