# STATUS 284 launcher: register + run the repeat-prompt cap A/B as a scheduled task
# (Start-Process children die with Shadow's step job; a task runs free).
schtasks /end /tn ShadowPleRep284 2>$null | Out-Null
schtasks /delete /tn ShadowPleRep284 /f 2>$null | Out-Null
schtasks /create /tn ShadowPleRep284 /tr "powershell.exe -ExecutionPolicy Bypass -File J:\ShadowZero\bench\agent-2026-12-03\ple_rep284.ps1" /sc once /st 00:00 /f
schtasks /run /tn ShadowPleRep284
$p = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_rep284\.ps1' } | Select-Object -First 1
if ($p) { Write-Host "STARTED PID $($p.ProcessId)" } else { Write-Host "task ran, wrapper not visible yet" }
