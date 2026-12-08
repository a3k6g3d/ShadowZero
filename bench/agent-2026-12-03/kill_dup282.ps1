$ws = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'cap_prompt282' })
foreach ($w in $ws) { "wrapper PID $($w.ProcessId) started $($w.CreationDate)" }
if ($ws.Count -gt 1) {
  $kill = $ws | Sort-Object CreationDate | Select-Object -Last 1
  Stop-Process -Id $kill.ProcessId -Force
  "killed newest wrapper $($kill.ProcessId)"
}
$left = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match 'cap_prompt282' -and $_.ProcessId -ne $PID })
"left: $($left.Count)"
foreach ($l in $left) { "alive PID $($l.ProcessId) started $($l.CreationDate)" }
