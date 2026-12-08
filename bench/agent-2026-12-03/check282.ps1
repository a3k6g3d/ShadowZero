Set-Location J:\ShadowZero
"LOG:"
Get-Content J:\ShadowZero\target\bench\prompt282-run.log -ErrorAction SilentlyContinue
""
"MARKERS:"
Get-Item "$env:TEMP\nsys_prompt282*" -ErrorAction SilentlyContinue | Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize | Out-String
"PROCS:"
Get-CimInstance Win32_Process | Where-Object { $_.Name -in 'shadowzero.exe','nsys.exe','profile.exe','python.exe' } | Select-Object ProcessId, Name | Format-Table -AutoSize | Out-String
"8081:"
try { (Invoke-RestMethod http://127.0.0.1:8081/v1/status -TimeoutSec 5).state } catch { 'no answer' }
"CLIENT OUT:"
Get-Content "$env:TEMP\nsys_prompt282.client.txt" -ErrorAction SilentlyContinue
"REP FILES:"
Get-Item J:\ShadowZero\bench\nsys-prompt282* -ErrorAction SilentlyContinue | Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize | Out-String
