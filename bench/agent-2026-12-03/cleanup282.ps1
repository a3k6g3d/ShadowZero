$ws = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'cap_prompt282' -and $_.ProcessId -ne $PID })
foreach ($w in $ws) { "killing wrapper PID $($w.ProcessId)"; Stop-Process -Id $w.ProcessId -Force -ErrorAction SilentlyContinue }
$sz = @(Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'shadowzero.exe' -and $_.CommandLine -match 'port 8095') -or $_.Name -in 'nsys.exe','profile.exe','64' })
foreach ($s in $sz) { "killing capture proc PID $($s.ProcessId) $($s.Name)"; Stop-Process -Id $s.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep 3
"left wrappers: $(@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'cap_prompt282' -and $_.ProcessId -ne $PID }).Count)"
"left capture: $(@(Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'shadowzero.exe' -and $_.CommandLine -match 'port 8095') -or $_.Name -in 'nsys.exe','profile.exe' }).Count)"
"port 8095: $(@(Get-NetTCPConnection -LocalPort 8095 -State Listen -ErrorAction SilentlyContinue).Count) listener(s)"
"8081 state:"
try { (Invoke-RestMethod http://127.0.0.1:8081/v1/status -TimeoutSec 10).state } catch { "no answer: $($_.Exception.Message)" }
Remove-Item "$env:TEMP\nsys_prompt282.done", "$env:TEMP\nsys_prompt282.wrapperdone", "$env:TEMP\nsys_prompt282.out", "$env:TEMP\nsys_prompt282.err", "$env:TEMP\nsys_prompt282.client.txt" -ErrorAction SilentlyContinue
Remove-Item J:\ShadowZero\bench\nsys-prompt282.nsys-rep -ErrorAction SilentlyContinue
"cleaned markers + stale rep"
