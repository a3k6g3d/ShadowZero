# STATUS 293b launcher/queue: waits for the full-warm run (ShadowPleWarm293) to print
# wrapperdone in target\bench\plewarm293-run.log, then starts the tail-warm run as its own
# scheduled task.  Runs as scheduled task ShadowPleWarm293Q itself, so it survives step
# deaths.  Never touches 8081 (a chat/step turn while parked would auto-resume it; this
# runner only reads log files).
$log1 = "J:\ShadowZero\target\bench\plewarm293-run.log"
$deadline = (Get-Date).AddHours(4)
$done = $false
while ((Get-Date) -lt $deadline) {
  Start-Sleep 60
  if (Test-Path $log1) {
    $t = Get-Content $log1 -ErrorAction SilentlyContinue | Select-String 'wrapperdone'
    if ($t) { $done = $true; break }
  }
}
if (-not $done) { "$(Get-Date -Format 'HH:mm:ss') queue_tail293: full-warm run never finished in 4h - NOT starting tail run" | Add-Content "J:\ShadowZero\target\bench\plewarmtail293-queue.log"; exit 1 }
"$(Get-Date -Format 'HH:mm:ss') queue_tail293: full-warm done, starting tail-warm run" | Add-Content "J:\ShadowZero\target\bench\plewarmtail293-queue.log"
schtasks /create /tn ShadowPleWarmTail293 /tr "powershell.exe -ExecutionPolicy Bypass -File J:\ShadowZero\bench\agent-2026-12-03\ple_warmtail293.ps1" /sc once /st 00:00 /f | Out-Null
schtasks /run /tn ShadowPleWarmTail293 | Out-Null
