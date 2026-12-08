# STATUS 283 A/B: PLE row cache cap (SHADOWZERO_PLE_CACHE_ROWS) 65536 vs 262144.
# Arms on fresh capped servers, port 8091, target-dev exe (rebuilt 12/4 20:50 + cache-cap edit), mixD18, A-B-B-A x2.
# A = default CAP 65536, B = SHADOWZERO_PLE_CACHE_ROWS=262144.
# Client runs the SAME 9.5k prompt TWICE per server: rep0 cold (should tie = noise check), rep1 warm (the signal).
# No SHADOWZERO_PLE_TIME in timing arms (the probe syncs the GPU before the join and changes timing).
param([int]$Rounds = 2)
Set-Location J:\ShadowZero
$log = "J:\ShadowZero\target\bench\plecap283-run.log"
function Say([string]$m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Add-Content $log; Write-Host $m }
function Park8081 { try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/park -Method Post -UseBasicParsing -TimeoutSec 300 | Out-Null; Say "8081 parked" } catch { Say "park FAILED: $_" } }
$mine = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_cap283\.ps1' -and $_.ProcessId -ne $PID }
if ($mine) { Say "dup guard: another ple_cap283 running ($($mine.ProcessId)) - exit"; exit 1 }
$model = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
Say "wrapper start PID $PID rounds $Rounds exe: $((Get-Item J:\ShadowZero\target-dev\release\shadowzero.exe).LastWriteTime)"
Start-Sleep 90
Park8081
$arms = @()
for ($r = 0; $r -lt $Rounds; $r++) { $arms += @("A", "B", "B", "A") }
foreach ($i in 0..($arms.Count - 1)) {
  $arm = $arms[$i]
  if ($arm -eq "A") { Remove-Item Env:SHADOWZERO_PLE_CACHE_ROWS -ErrorAction SilentlyContinue } else { $env:SHADOWZERO_PLE_CACHE_ROWS = "262144" }
  for ($try = 1; $try -le 2; $try++) {
    Park8081
    $srvout = "J:\ShadowZero\target\bench\plecap283-srv-$i.txt"
    Say "arm $arm rep $i try $try : starting capped server 8091"
    $p = Start-Process -FilePath "powershell.exe" -ArgumentList @(
      "-ExecutionPolicy", "Bypass", "-File", "J:\ShadowZero\tools\run_capped.ps1",
      "-CapGiB", "44", "-FloorGiB", "3", "-Out", $srvout,
      "-Exe", "J:\ShadowZero\target-dev\release\shadowzero.exe",
      "-Arguments", ('"serve ' + $model + ' --port 8091 --ctx 65536"')) -PassThru -WindowStyle Hidden
    $up = $false
    for ($k = 0; $k -lt 100; $k++) { Start-Sleep 3; try { if ((Invoke-WebRequest http://127.0.0.1:8091/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) { $up = $true; break } } catch {}
      if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { break } }
    if (-not $up) {
      Say "arm $arm rep $i try $try : server NOT up - log follows"
      Get-Content $srvout, "$srvout.err" -ErrorAction SilentlyContinue | Select-Object -First 25 | ForEach-Object { Say "  srv: $_" }
      try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
      continue
    }
    Say "arm $arm rep $i : server up, running warm client (2x same prompt)"
    python J:\ShadowZero\bench\agent-2026-12-03\ple_warm_client.py --port 8091 --tag "${arm}${i}" 2>&1 | Add-Content $log
    try { Invoke-WebRequest http://127.0.0.1:8091/shutdown -Method Post -UseBasicParsing -TimeoutSec 10 | Out-Null } catch {}
    $p.WaitForExit(600000) | Out-Null
    Say "arm $arm rep $i : server stopped"
    break
  }
}
try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/resume -Method Post -UseBasicParsing -TimeoutSec 600 | Out-Null; Say "8081 resumed" } catch { Say "resume FAILED: $_" }
for ($k = 0; $k -lt 40; $k++) { Start-Sleep 15; try { $s = (Invoke-WebRequest http://127.0.0.1:8081/health -UseBasicParsing -TimeoutSec 3).StatusCode; $st = (Invoke-WebRequest http://127.0.0.1:8081/v1/status -UseBasicParsing -TimeoutSec 3).Content; Say "8081 health $s state loaded"; if ($st -match '"busy":false') { break } } catch {} }
"$(Get-Date -Format 'HH:mm:ss') wrapperdone" | Add-Content $log
Say "wrapper done"
