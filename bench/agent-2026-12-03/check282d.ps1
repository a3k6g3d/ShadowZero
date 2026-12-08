"NOW: $(Get-Date -Format 'HH:mm:ss')"
"8081 state: $(try { (Invoke-RestMethod http://127.0.0.1:8081/v1/status -TimeoutSec 10).state } catch { 'no answer' })"
"GPU:"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
$os = Get-CimInstance Win32_OperatingSystem
"FREE RAM GiB: $([math]::Round($os.FreePhysicalMemory/1024/1024, 2))  Total: $([math]::Round($os.TotalVisibleMemorySize/1024/1024, 2))"
"Top RAM consumers:"
Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First 8 Name, Id, @{n='WS_GiB';e={[math]::Round($_.WorkingSet64/1GB,2)}} | Format-Table -AutoSize | Out-String
"shadowzero procs:"
Get-CimInstance Win32_Process -Filter "Name='shadowzero.exe'" | ForEach-Object { "  PID $($_.ProcessId) :: $($_.CommandLine)" }
"wrapper tree (any powershell with cap_prompt282 or nsys_decode_capture):"
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'cap_prompt282|nsys_decode_capture|prompt282' -and $_.ProcessId -ne $PID } | ForEach-Object { "  PID $($_.ProcessId) $($_.Name)" }
"nsys temp qdstrm dirs:"
Get-ChildItem "$env:TEMP\nsys-a3k6g" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 5 Name, Length, LastWriteTime | Format-Table -AutoSize | Out-String
