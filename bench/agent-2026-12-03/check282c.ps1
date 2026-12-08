"NOW: $(Get-Date -Format 'HH:mm:ss')"
"WRAPPER 27156: $(if (Get-Process -Id 27156 -ErrorAction SilentlyContinue) {'alive'} else {'GONE'})"
"nsys/profile/shadowzero-8095 procs:"
Get-CimInstance Win32_Process | Where-Object { $_.Name -in 'nsys.exe','profile.exe','nvprof.exe' -or ($_.Name -eq 'shadowzero.exe') } | ForEach-Object { "  PID $($_.ProcessId) $($_.Name) :: $($_.CommandLine.Substring(0,[Math]::Min(120,$_.CommandLine.Length)))" }
"FREE MB: $({ Get-Counter '\Memory\Available MBytes' -ErrorAction SilentlyContinue }.CounterSamples.CookedValue)"
"NSYS OUT ($((Get-Item $env:TEMP\nsys_prompt282.out -ErrorAction SilentlyContinue).Length) B):"
Get-Content "$env:TEMP\nsys_prompt282.out" -ErrorAction SilentlyContinue
"NSYS ERR:"
Get-Content "$env:TEMP\nsys_prompt282.err" -ErrorAction SilentlyContinue
"CLIENT TXT:"
Get-Content "$env:TEMP\nsys_prompt282.client.txt" -ErrorAction SilentlyContinue
"8095 health:"
try { (Invoke-WebRequest http://127.0.0.1:8095/health -UseBasicParsing -TimeoutSec 3).StatusCode } catch { 'not up' }
"LOG tail:"
Get-Content J:\ShadowZero\target\bench\prompt282-run.log -ErrorAction SilentlyContinue | Select-Object -Last 10
"REP:"
Get-Item J:\ShadowZero\bench\nsys-prompt282* -ErrorAction SilentlyContinue | Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize | Out-String
