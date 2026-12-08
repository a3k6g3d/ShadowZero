# STATUS 290 launcher: multi-turn cap A/B as a scheduled task (runs free of Shadow's step job).
schtasks /end /tn ShadowPleTurn290 2>$null | Out-Null
schtasks /delete /tn ShadowPleTurn290 /f 2>$null | Out-Null
schtasks /create /tn ShadowPleTurn290 /tr "powershell.exe -ExecutionPolicy Bypass -File J:\ShadowZero\bench\agent-2026-12-03\ple_turn290.ps1" /sc once /st 00:00 /f
schtasks /run /tn ShadowPleTurn290
$p = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_turn290\.ps1' } | Select-Object -First 1
if ($p) { Write-Host "STARTED PID $($p.ProcessId)" } else { Write-Host "task ran, wrapper not visible yet" }
