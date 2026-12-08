schtasks /delete /tn ShadowPleCap283 /f 2>&1 | Out-Null
schtasks /create /tn ShadowPleDiag283 /tr "powershell.exe -ExecutionPolicy Bypass -File J:\ShadowZero\bench\agent-2026-12-03\ple_diag283.ps1" /sc once /st 00:00 /f | Out-Null
schtasks /run /tn ShadowPleDiag283 | Out-Null
Start-Sleep 12
$p = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_diag283\.ps1' }
if ($p) { "STARTED PID $($p.ProcessId)" } else { "NOT STARTED" }
