"NSYS OUT:"
Get-Content "$env:TEMP\nsys_prompt282.out" -ErrorAction SilentlyContinue
""
"NSYS ERR:"
Get-Content "$env:TEMP\nsys_prompt282.err" -ErrorAction SilentlyContinue
""
"CMDLINES:"
Get-CimInstance Win32_Process | Where-Object { $_.Name -in 'shadowzero.exe','python.exe','cmd.exe','powershell.exe' } | ForEach-Object { "{0} {1} :: {2}" -f $_.ProcessId, $_.Name, ($_.CommandLine -replace '\s+', ' ') }
""
"FREE MB:"
{ Get-Counter '\Memory\Available MBytes' -ErrorAction SilentlyContinue }.CounterSamples.CookedValue
"GPU:"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
