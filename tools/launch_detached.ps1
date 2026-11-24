# Launches a command FULLY detached from the calling shell: WMI creates the process (parent = the WMI
# service, its own console), so when the agent's PowerShell exits and cleans up its child tree, this
# job keeps running.  A bench harness started with `Start-Process` or `>` inside a cmd call died with
# the call (2026-11-23, the tool terminates lingering children that keep the shell's pipes open).
#
#   powershell -File tools/launch_detached.ps1 -Command 'python tools\spec_decode_ab.py' -WorkDir J:\ShadowZero -Log J:\ShadowZero\target\bench\x\run.log
param([Parameter(Mandatory = $true)][string]$Command, [string]$WorkDir = (Get-Location).Path, [string]$Log = 'detached.out.txt')
$cmdline = 'cmd.exe /c "' + $Command + ' > "' + $Log + '" 2>&1"'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmdline; CurrentDirectory = $WorkDir }
if ($r.ReturnValue -ne 0) { "launch FAILED, ReturnValue $($r.ReturnValue)"; exit 1 }
"detached PID $($r.ProcessId)  log: $Log"
