# STATUS 285: cold first-pass ticket-alignment A/B (session.rs pair-path enqueue re-split).
# ONE server load per session, ONE cold 9.5k prompt (fresh PleCache = the first pass, where the old
# enqueue left the exec's last sub-chunk with no ticket: seq5 waited 0 ms then read 1,380 ms inline).
# A = SHADOWZERO_PLE_ALIGN=0 (old one-ticket-per-pair-sub), B = default (aligned per main's own rows).
# 8 wall sessions A-B-B-A x2 (no probe), then 2 mechanism sessions PA/PB with SHADOWZERO_PLE_TIME=1
# (their prompt_ms is inflated by the probe's syncs - they are for the PLE_TIME lines in srv .err only).
# target-dev exe (built 12/05, has the fix + the off-switch). 8081 parked per session; wrapper resumes it.
param([int]$Rounds = 2)
Set-Location J:\ShadowZero
$log = "J:\ShadowZero\target\bench\pleab285-run.log"
function Say([string]$m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Add-Content $log; Write-Host $m }
function Park8081 { try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/park -Method Post -UseBasicParsing -TimeoutSec 300 | Out-Null; Say "8081 parked" } catch { Say "park FAILED: $_" } }
$mine = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_ab285\.ps1' -and $_.ProcessId -ne $PID }
if ($mine) { Say "dup guard: another ple_ab285 running ($($mine.ProcessId)) - exit"; exit 1 }
$model = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
Say "wrapper start PID $PID rounds $Rounds exe: $((Get-Item J:\ShadowZero\target-dev\release\shadowzero.exe).LastWriteTime)"
Start-Sleep 90
$arms = @()
for ($r = 0; $r -lt $Rounds; $r++) { $arms += @("A", "B", "B", "A") }
$arms += @("PA", "PB")
foreach ($i in 0..($arms.Count - 1)) {
  $arm = $arms[$i]
  Remove-Item Env:SHADOWZERO_PLE_CACHE_ROWS -ErrorAction SilentlyContinue
  Remove-Item Env:SHADOWZERO_PLE_TIME -ErrorAction SilentlyContinue
  Remove-Item Env:SHADOWZERO_PLE_ALIGN -ErrorAction SilentlyContinue
  if ($arm.StartsWith("A") -or $arm.StartsWith("PA")) { $env:SHADOWZERO_PLE_ALIGN = "0" }
  if ($arm.StartsWith("P")) { $env:SHADOWZERO_PLE_TIME = "1" }
  for ($try = 1; $try -le 2; $try++) {
    Park8081
    $srvout = "J:\ShadowZero\target\bench\pleab285-srv-$i.txt"
    Say "session $arm ($i) try $try : starting capped server 8091 (ONE load, ONE cold prompt)"
    $p = Start-Process -FilePath "powershell.exe" -ArgumentList @(
      "-ExecutionPolicy", "Bypass", "-File", "J:\ShadowZero\tools\run_capped.ps1",
      "-CapGiB", "44", "-FloorGiB", "3", "-Out", $srvout,
      "-Exe", "J:\ShadowZero\target-dev\release\shadowzero.exe",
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
    Say "session $arm ($i) : server up, ONE cold prompt (pleab285-$arm$i.jsonl)"
    python J:\ShadowZero\bench\agent-2026-12-03\ple_ab285_client.py --port 8091 --tag "${arm}${i}" 2>&1 | Add-Content $log
    if ($arm.StartsWith("P")) {
      Say "session $arm ($i) : PLE_TIME lines from $srvout.err:"
      Select-String -Path "$srvout.err" -Pattern "PLE_TIME" | Select-Object -First 12 | ForEach-Object { Say "  $($_.Line)" }
    }
    try { Invoke-WebRequest http://127.0.0.1:8091/shutdown -Method Post -UseBasicParsing -TimeoutSec 10 | Out-Null } catch {}
    $p.WaitForExit(600000) | Out-Null
    Say "session $arm ($i) : server stopped"
    break
  }
}
try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/resume -Method Post -UseBasicParsing -TimeoutSec 600 | Out-Null; Say "8081 resumed" } catch { Say "resume FAILED: $_" }
for ($k = 0; $k -lt 40; $k++) { Start-Sleep 15; try { $s = (Invoke-WebRequest http://127.0.0.1:8081/health -UseBasicParsing -TimeoutSec 3).StatusCode; $st = (Invoke-WebRequest http://127.0.0.1:8081/v1/status -UseBasicParsing -TimeoutSec 3).Content; Say "8081 health $s"; if ($st -match '"busy":false') { break } } catch {} }
"$(Get-Date -Format 'HH:mm:ss') wrapperdone" | Add-Content $log
Say "wrapper done"
