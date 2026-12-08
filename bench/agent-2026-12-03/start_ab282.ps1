# Register + run the STATUS 282 A/B detached (scheduled task, survives Shadow's step job).
schtasks /delete /tn ShadowPrompt282 /f 2>&1 | Out-Null
schtasks /create /tn ShadowPleAb282 /tr "powershell.exe -ExecutionPolicy Bypass -File J:\ShadowZero\bench\agent-2026-12-03\ple_ab282.ps1" /sc once /st 00:00 /f
schtasks /run /tn ShadowPleAb282
Start-Sleep 5
$w = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'ple_ab282\.ps1' } | Select-Object -First 1
if ($w) { "wrapper running PID $($w.ProcessId)" } else { "wrapper NOT found" }
