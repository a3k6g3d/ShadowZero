# STATUS 282 prep: fresh 15k-prompt nsys profile of the outside-loop time.
# Every step is logged to J:\ShadowZero\target\bench\prompt282-run.log so a detached death is visible.
# Guard: refuse to start if another cap_prompt282 wrapper is alive.
$ErrorActionPreference = 'Continue'
$log = 'J:\ShadowZero\target\bench\prompt282-run.log'
function Say($m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Out-File -Append -Encoding ascii $log }
$dups = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\cap_prompt282\.ps1' -and $_.ProcessId -ne $PID })
if ($dups.Count -gt 0) { Say "REFUSED: $($dups.Count) other wrapper(s) alive: $($dups.ProcessId -join ', ')"; exit 1 }
Say "wrapper start PID $PID"
Set-Location J:\ShadowZero
$Tag = 'prompt282'
$sp = $env:TEMP
Remove-Item "$sp\nsys_$Tag.done", "$sp\nsys_$Tag.out", "$sp\nsys_$Tag.err", "$sp\nsys_$Tag.client.txt", "$sp\nsys_$Tag.resumed" -ErrorAction SilentlyContinue
# Wait for Shadow's launching step to end: every Shadow turn is a chat request on 8081, and a chat
# request while parked wakes the engine (engine.rs:456) - parking before that last turn would resume
# 8081 mid-capture. 90 s covers the launch + finish turns.
Say 'waiting 90 s for the launching step to end before parking'
Start-Sleep 90
try { Invoke-RestMethod -Method Post http://127.0.0.1:8081/v1/engine/park -TimeoutSec 180 | Out-Null; Say '8081 parked' } catch { Say "park FAILED: $($_.Exception.Message)" }
& J:\ShadowZero\tools\nsys_decode_capture.ps1 -Tag $Tag -Model 'J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18' -Client 'J:\ShadowZero\tools\nsys_prompt_client.py' -CapGiB 44 -FloorGiB 3 2>&1 | ForEach-Object { Say "cap: $_" }
$ok = $false
for ($i = 0; $i -lt 150; $i++) {
  if (Test-Path "$sp\nsys_$Tag.done") { $ok = $true; break }
  Start-Sleep 10
}
Say "capture done marker: $ok"
try { Invoke-RestMethod -Method Post http://127.0.0.1:8081/v1/engine/resume -TimeoutSec 600 | Out-Null; Say '8081 resume posted' } catch { Say "resume FAILED: $($_.Exception.Message)" }
Start-Sleep 10
try { $h = (Invoke-WebRequest http://127.0.0.1:8081/health -UseBasicParsing -TimeoutSec 10).StatusCode } catch { $h = $_.Exception.Message }
Say "8081 health: $h"
try { $s = (Invoke-RestMethod http://127.0.0.1:8081/v1/status -TimeoutSec 60).state } catch { $s = $_.Exception.Message }
Say "8081 state: $s"
Say 'resumed-marker'
'done' | Out-File "$sp\nsys_$Tag.wrapperdone"
