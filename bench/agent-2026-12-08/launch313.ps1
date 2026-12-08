$free = [math]::Round(((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB), 1)
Write-Output ("FreePhysGiB=" + $free)
schtasks /create /tn ShadowTier313 /tr "powershell.exe -ExecutionPolicy Bypass -File J:\ShadowZero\bench\agent-2026-12-08\tier_sweep313.ps1" /sc once /st 00:00 /f
schtasks /run /tn ShadowTier313
Start-Sleep -Seconds 20
schtasks /query /tn ShadowTier313 /fo LIST | Select-String 'Status|Last Run Time|Last Result'
Get-Process shadowzero -ErrorAction SilentlyContinue | Select-Object Id, StartTime | Format-Table -AutoSize | Out-String
