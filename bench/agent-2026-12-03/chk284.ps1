# STATUS 284 status check - no HTTP to 8081 (parked engine auto-resumes on any request)
Write-Host "== log tail =="
Get-Content J:\ShadowZero\target\bench\plerep284-run.log -ErrorAction SilentlyContinue | Select-Object -Last 12
Write-Host "`n== wrapper =="
$w = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'ple_rep284' }
if ($w) { Write-Host ("WRAPPER ALIVE: " + ($w.ProcessId -join ',')) } else { Write-Host "wrapper GONE" }
Write-Host "`n== result files =="
Get-ChildItem J:\ShadowZero\target\bench\plerep284-*.jsonl -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ("{0} {1} B {2}" -f $_.Name, $_.Length, $_.LastWriteTime) }
Write-Host "`n== shadowzero procs =="
Get-CimInstance Win32_Process -Filter "Name='shadowzero.exe'" | ForEach-Object { Write-Host ("sz pid " + $_.ProcessId) }
Write-Host ("free RAM GiB: " + [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,1))
