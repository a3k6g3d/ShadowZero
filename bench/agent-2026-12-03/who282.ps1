$all = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'powershell|cmd' -and $_.CommandLine -match 'cap_prompt282|check282|kill_dup282|cleanup282' })
foreach ($a in $all) { "MATCH PID $($a.ProcessId) $($a.Name) :: $($a.CommandLine.Substring(0, [Math]::Min(150, $a.CommandLine.Length)))" }
"---"
"wrappers alive (excluding this script's tree):"
$keep = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\cap_prompt282\.ps1' })
foreach ($k in $keep) { "  PID $($k.ProcessId) started $($k.CreationDate)" }
$sz = @(Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'shadowzero.exe' -and $_.CommandLine -match 'port 8095') -or $_.Name -in 'nsys.exe','profile.exe' })
"capture procs: $($sz.Count)"
foreach ($s in $sz) { "  PID $($s.ProcessId) $($s.Name)" }
"8081: $(try { (Invoke-RestMethod http://127.0.0.1:8081/v1/status -TimeoutSec 10).state } catch { 'no answer' })"
