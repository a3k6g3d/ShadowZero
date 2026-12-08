# STATUS 290: multi-turn growth A/B on the cap flip (user's pick 2026-12-05).
# ONE fresh server per session (cold load), then ONE chat of 6 turns with a growing
# history (~9.5k -> ~17.5k tokens): every turn re-feeds the history, so PLE re-reads
# scale with growth. Arms A-B-B-A x2 then PA8/PB9 probe (SHADOWZERO_PLE_TIME=1):
#   A = SHADOWZERO_PLE_CACHE_ROWS=65536 (old cap), B = unset (new default 262144).
# Uses the LIVE target\release exe (built 12/05 20:53) - measures what 8081 actually runs.
# 8081 parked per session (a chat turn may auto-resume it; each session re-parks).
param([int]$Rounds = 2)
Set-Location J:\ShadowZero
$log = "J:\ShadowZero\target\bench\pleturn290-run.log"
function Say([string]$m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Add-Content $log; Write-Host $m }
function Park8081 { try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/park -Method Post -UseBasicParsing -TimeoutSec 300 | Out-Null; Say "8081 parked" } catch { Say "park FAILED: $_" } }
$mine = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_turn290\.ps1' -and $_.ProcessId -ne $PID }
if ($mine) { Say "dup guard: another ple_turn290 running ($($mine.ProcessId)) - exit"; exit 1 }
$model = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
Say "wrapper start PID $PID rounds $Rounds exe: $((Get-Item J:\ShadowZero\target\release\shadowzero.exe).LastWriteTime)"
Start-Sleep 90
$arms = @()
for ($r = 0; $r -lt $Rounds; $r++) { $arms += @("A", "B", "B", "A") }
$arms += @("PA", "PB")
foreach ($i in 0..($arms.Count - 1)) {
  $arm = $arms[$i]
  if ($arm -eq "A" -or $arm -eq "PA") { $env:SHADOWZERO_PLE_CACHE_ROWS = "65536" } else { Remove-Item Env:SHADOWZERO_PLE_CACHE_ROWS -ErrorAction SilentlyContinue }
  if ($arm -eq "PA" -or $arm -eq "PB") { $env:SHADOWZERO_PLE_TIME = "1" } else { Remove-Item Env:SHADOWZERO_PLE_TIME -ErrorAction SilentlyContinue }
  for ($try = 1; $try -le 2; $try++) {
    Park8081
    $srvout = "J:\ShadowZero\target\bench\pleturn290-srv-$i.txt"
    Say "session $arm ($i) try $try : starting capped server 8091 (ONE load, then 6-turn growing chat)"
    $p = Start-Process -FilePath "powershell.exe" -ArgumentList @(
      "-ExecutionPolicy", "Bypass", "-File", "J:\ShadowZero\tools\run_capped.ps1",
      "-CapGiB", "44", "-FloorGiB", "3", "-Out", $srvout,
      "-Exe", "J:\ShadowZero\target\release\shadowzero.exe",
      "-Arguments", ('"serve ' + $model + ' --port 8091 --ctx 65536"')) -PassThru -WindowStyle Hidden
    $up = $false
    for ($k = 0; $k -lt 100; $k++) { Start-Sleep 3; try { if ((Invoke-WebRequest http://127.0.0.1:8091/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) { $up = $true; break } } catch {}
      if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { break } }
    if (-not $up) {
      Say "session $arm ($i) try $try : server NOT up - log follows"
      Get-Content $srvout, "$srvout.err" -ErrorAction SilentlyContinue | Select-Object -First 25 | ForEach-Object { Say "  srv: $_" }
      try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
      continue
    }
    Say "session $arm ($i) : server up, 6 growing turns (history 9.5k -> 17.5k tokens)"
    python J:\ShadowZero\bench\agent-2026-12-03\ple_turn_client.py --port 8091 --tag "${arm}${i}" 2>&1 | Add-Content $log
    if ($arm -eq "PA" -or $arm -eq "PB") {
      Say "session $arm ($i) : first 14 PLE_TIME lines from server stderr"
      Select-String -Path "$srvout.err" -Pattern "PLE_TIME" -ErrorAction SilentlyContinue | Select-Object -First 14 | ForEach-Object { Say "  $_" }
    }
    try { Invoke-WebRequest http://127.0.0.1:8091/shutdown -Method Post -UseBasicParsing -TimeoutSec 10 | Out-Null } catch {}
    $p.WaitForExit(600000) | Out-Null
    Say "session $arm ($i) : server stopped"
    break
  }
}
try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/resume -Method Post -UseBasicParsing -TimeoutSec 600 | Out-Null; Say "8081 resumed" } catch { Say "resume FAILED: $_" }
for ($k = 0; $k -lt 40; $k++) { Start-Sleep 15; try { $s = (Invoke-WebRequest http://127.0.0.1:8081/health -UseBasicParsing -TimeoutSec 3).StatusCode; $st = (Invoke-WebRequest http://127.0.0.1:8081/v1/status -UseBasicParsing -TimeoutSec 3).Content; Say "8081 health $s state loaded"; if ($st -match '"busy":false') { break } } catch {} }
"$(Get-Date -Format 'HH:mm:ss') wrapperdone" | Add-Content $log
Say "wrapper done"
