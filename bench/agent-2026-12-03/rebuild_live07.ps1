# rebuild_live07.ps1 - detached wrapper (scheduled task) that runs tools/rebuild_restart.ps1
# for the live 8081 server on 2026-12-07 (STATUS 302 grep fix) and logs to
# target\bench\rebuild-restart-2026-12-07.log. Ends with "wrapperdone".
# Run as: schtasks /run /tn ShadowRebuild07
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$log = "J:\ShadowZero\target\bench\rebuild-restart-2026-12-07.log"
function Say($m) { Add-Content -Path $log -Value ("[{0}] {1}" -f (Get-Date -Format HH:mm:ss), $m) }
Say "wrapper start PID $($PID)"
# grace: let Shadow's launching turn finish and the chat snapshot flush BEFORE the engine is stopped
Say "waiting 90 s for the agent turn to complete"
Start-Sleep 90
# dup guard: only one rebuild wrapper allowed (match only THIS wrapper's file name)
$mine = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'rebuild_live07\.ps1' -and $_.ProcessId -ne $PID }
if ($mine) { Say "another wrapper already running (PID $($mine.ProcessId)) - exit"; exit 0 }
& J:\ShadowZero\tools\rebuild_restart.ps1 *>&1 | ForEach-Object { Add-Content -Path $log -Value $_ }
$rc = $LASTEXITCODE
Say "rebuild_restart exit $rc"
Say "wrapperdone"
