# STATUS 282 prep v4: run the park-capture-resume wrapper as a SCHEDULED TASK -
# fully outside ShadowZero's process tree (immune to job-close kills and console ^C).
$log = 'J:\ShadowZero\target\bench\prompt282-run.log'
Remove-Item $log, "$env:TEMP\nsys_prompt282.done", "$env:TEMP\nsys_prompt282.wrapperdone", "$env:TEMP\nsys_prompt282.out", "$env:TEMP\nsys_prompt282.err", "$env:TEMP\nsys_prompt282.client.txt", J:\ShadowZero\bench\nsys-prompt282.nsys-rep -ErrorAction SilentlyContinue
schtasks /delete /tn ShadowPrompt282 /f 2>&1 | Out-Null
schtasks /create /tn ShadowPrompt282 /tr "powershell.exe -ExecutionPolicy Bypass -File J:\ShadowZero\bench\agent-2026-12-03\cap_prompt282.ps1" /sc once /st 00:00 /f
schtasks /run /tn ShadowPrompt282
Start-Sleep 40
"task state:"
schtasks /query /tn ShadowPrompt282 /fo LIST | Select-String 'Status|Last Run Time|Last Result'
"LOG:"
Get-Content $log -ErrorAction SilentlyContinue
"nsys child:"
(Get-CimInstance Win32_Process | Where-Object { $_.Name -in 'nsys.exe','profile.exe' -or ($_.Name -eq 'shadowzero.exe' -and $_.CommandLine -match 'port 8095') } | Measure-Object).Count
"8081: $(try { (Invoke-RestMethod http://127.0.0.1:8081/v1/status -TimeoutSec 10).state } catch { 'no answer' })"
