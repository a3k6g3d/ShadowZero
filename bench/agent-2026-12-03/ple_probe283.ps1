# STATUS 283: run ONE 9k-class prompt on a capped test server with SHADOWZERO_PLE_TIME=1.
# The new forward.rs phase counters (row-list build / cache scan / file reads / decode /
# insert / gather / single rows / join wait) print cumulative "SHADOWZERO_PLE_STATS" lines
# at every ple_prefetch_wait_seq join -> they land in the server .err log.
# Park 8081 (re-park before the arm: a chat turn auto-resumes it), load target-dev exe on
# 8091 via run_capped, run ple_smoke_client.py, shutdown, resume 8081.
Set-Location J:\ShadowZero
$log = "J:\ShadowZero\target\bench\pleprobe283-run.log"
function Say([string]$m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Add-Content $log; Write-Host $m }
function Park8081 { try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/park -Method Post -UseBasicParsing -TimeoutSec 300 | Out-Null; Say "8081 parked" } catch { Say "park FAILED: $_" } }
$mine = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_probe283\.ps1' -and $_.ProcessId -ne $PID }
if ($mine) { Say "dup guard: another ple_probe283 running ($($mine.ProcessId)) - exit"; exit 1 }
$env:SHADOWZERO_PLE_TIME = "1"
$srvout = "J:\ShadowZero\target\bench\pleprobe283-srv.txt"
Remove-Item $srvout, "$srvout.err" -ErrorAction SilentlyContinue
$model = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
Say "wrapper start PID $PID exe: $((Get-Item J:\ShadowZero\target-dev\release\shadowzero.exe).LastWriteTime)"
Start-Sleep 90
Park8081
Say "starting capped server 8091 (PLE_TIME=1)"
$p = Start-Process -FilePath "powershell.exe" -ArgumentList @(
  "-ExecutionPolicy", "Bypass", "-File", "J:\ShadowZero\tools\run_capped.ps1",
  "-CapGiB", "44", "-FloorGiB", "3", "-Out", $srvout,
  "-Exe", "J:\ShadowZero\target-dev\release\shadowzero.exe",
  "-Arguments", ('"serve ' + $model + ' --port 8091 --ctx 65536"')) -PassThru -WindowStyle Hidden
$up = $false
for ($k = 0; $k -lt 100; $k++) { Start-Sleep 3; try { if ((Invoke-WebRequest http://127.0.0.1:8091/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) { $up = $true; break } } catch {}
  if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { break } }
if (-not $up) {
  Say "server NOT up - log follows"
  Get-Content $srvout, "$srvout.err" -ErrorAction SilentlyContinue | Select-Object -First 25 | ForEach-Object { Say "  srv: $_" }
  try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
  try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/resume -Method Post -UseBasicParsing -TimeoutSec 600 | Out-Null } catch {}
  "$(Get-Date -Format 'HH:mm:ss') wrapperdone" | Add-Content $log
  exit 1
}
Say "server up, running smoke client"
python J:\ShadowZero\bench\agent-2026-12-03\ple_smoke_client.py 2>&1 | Add-Content "J:\ShadowZero\target\bench\pleprobe283-client.txt"
Say "client done, stopping server"
try { Invoke-WebRequest http://127.0.0.1:8091/shutdown -Method Post -UseBasicParsing -TimeoutSec 10 | Out-Null } catch {}
$p.WaitForExit(600000) | Out-Null
Say "server stopped"
try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/resume -Method Post -UseBasicParsing -TimeoutSec 600 | Out-Null; Say "8081 resumed" } catch { Say "resume FAILED: $_" }
for ($k = 0; $k -lt 40; $k++) { Start-Sleep 15; try { $s = (Invoke-WebRequest http://127.0.0.1:8081/health -UseBasicParsing -TimeoutSec 3).StatusCode; $st = (Invoke-WebRequest http://127.0.0.1:8081/v1/status -UseBasicParsing -TimeoutSec 3).Content; Say "8081 health $s"; if ($st -match '"busy":false') { break } } catch {} }
"$(Get-Date -Format 'HH:mm:ss') wrapperdone" | Add-Content $log
Say "wrapper done"
