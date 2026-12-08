# STATUS 306 gate: re-measure the host's time in a verify layer on the CURRENT build,
# before deciding whether a graph-replayed device copy-list is worth building.
# STATUS 107's split (fetch copies 35.0 us, host total 140 us) predates shared-early,
# fetch-first and cuMemcpyBatchAsync (all shipped since), so its numbers are stale.
# One capped server on 8091 with SHADOWZERO_VTIME=1 (target-dev exe), kv_ram_client
# 60000 2 (greedy): ~1,000 verify layers -> two vtime report lines in the .err log.
Set-Location J:\ShadowZero
$log = "J:\ShadowZero\target\bench\vtime306-run.log"
function Say([string]$m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Add-Content $log; Write-Host $m }
function Park8081 { try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/park -Method Post -UseBasicParsing -TimeoutSec 300 | Out-Null; Say "8081 parked" } catch { Say "park FAILED: $_" } }
function FreePort8091 {
  for ($k = 0; $k -lt 20; $k++) {
    $c = Get-NetTCPConnection -LocalPort 8091 -State Listen -ErrorAction SilentlyContinue
    if (-not $c) { return $true }
    $pr = Get-Process -Id $c[0].OwningProcess -ErrorAction SilentlyContinue
    if ($pr -and $pr.ProcessName -like "shadowzero*") { Say "port 8091 held by $($pr.ProcessName) PID $($pr.Id) - killing"; Stop-Process -Id $pr.Id -Force -ErrorAction SilentlyContinue }
    else { Say "port 8091 held by unexpected $($pr.ProcessName) PID $($pr.Id) - waiting" }
    Start-Sleep 3
  }
  return $false
}
# Anchor to the END of the command line: a real wrapper's cmdline ends with the script
# path; a shell that merely mentions it (my schtasks /create, a grep) does not.
$mine = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File\s+J:\\ShadowZero\\bench\\agent-2026-12-07\\vtime_306\.ps1"?\s*$' -and $_.ProcessId -ne $PID }
$model = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
$exe = "J:\ShadowZero\target-dev\release\shadowzero.exe"
Say "wrapper start PID $PID exe: $((Get-Item $exe).LastWriteTime)"
Start-Sleep 90
for ($try = 1; $try -le 2; $try++) {
  Park8081
  if (-not (FreePort8091)) { Say "try $try : port 8091 never freed - abort"; break }
  $srvout = "J:\ShadowZero\target\bench\vtime306-srv.txt"
  $env:SHADOWZERO_VTIME = "1"
  Say "try $try : starting capped server 8091 SHADOWZERO_VTIME=1"
  $p = Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-ExecutionPolicy", "Bypass", "-File", "J:\ShadowZero\tools\run_capped.ps1",
    "-CapGiB", "44", "-FloorGiB", "3", "-Out", $srvout,
    "-Exe", $exe,
    "-Arguments", ('"serve ' + $model + ' --port 8091 --ctx 65536"')) -PassThru -WindowStyle Hidden
  $up = $false
  for ($k = 0; $k -lt 100; $k++) { Start-Sleep 3; try { if ((Invoke-WebRequest http://127.0.0.1:8091/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) { $up = $true; break } } catch {}
    if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { break } }
  if (-not $up) {
    Say "try $try : server NOT up - log follows"
    Get-Content $srvout, "$srvout.err" -ErrorAction SilentlyContinue | Select-Object -First 25 | ForEach-Object { Say "  srv: $_" }
    try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
    continue
  }
  Say "server up - kv_ram_client 8091 60000 2 (greedy)"
  python J:\ShadowZero\tools\kv_ram_client.py 8091 60000 2 2>&1 | Add-Content $log
  try { Invoke-WebRequest http://127.0.0.1:8091/shutdown -Method Post -UseBasicParsing -TimeoutSec 10 | Out-Null } catch {}
  $p.WaitForExit(600000) | Out-Null
  Say "server stopped"
  break
}
Say "vtime lines from the server's err log:"
Select-String -Path "J:\ShadowZero\target\bench\vtime306-srv.txt.err" -Pattern "^vtime:" -ErrorAction SilentlyContinue | ForEach-Object { Say "  $($_.Line)" }
Say "speculation lines:"
Select-String -Path "J:\ShadowZero\target\bench\vtime306-srv.txt.err" -Pattern "speculation:" -ErrorAction SilentlyContinue | Select-Object -Last 4 | ForEach-Object { Say "  $($_.Line)" }
try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/resume -Method Post -UseBasicParsing -TimeoutSec 600 | Out-Null; Say "8081 resumed" } catch { Say "resume FAILED: $_" }
for ($k = 0; $k -lt 40; $k++) { Start-Sleep 15; try { $s = (Invoke-WebRequest http://127.0.0.1:8081/health -UseBasicParsing -TimeoutSec 3).StatusCode; $st = (Invoke-WebRequest http://127.0.0.1:8081/v1/status -UseBasicParsing -TimeoutSec 3).Content; Say "8081 health $s"; if ($st -match '"busy":false') { break } } catch {} }
"$(Get-Date -Format 'HH:mm:ss') wrapperdone" | Add-Content $log
Say "wrapper done"
