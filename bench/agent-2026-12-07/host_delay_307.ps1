# STATUS 307 EXPOSURE TEST: is the host's ~150 us/layer rebuild in a verify pass EXPOSED
# (GPU idle while it runs) or hidden behind the GPU's tail? Inject SHADOWZERO_HOST_DELAY
# microseconds of host spin at the end of every verify layer's host work (session.rs,
# gated exactly like vtime so both arms pay the same vtime bookkeeping).
# A-B-B-A at session level: arm A = delay 0, arm B = delay 150; two client reps per arm.
# If B's decode drops by roughly 150us x 48 MoE layers as a share of the check pass
# (~15%), the host is exposed and a graph-replayed copy-list is worth building;
# if the loss is inside +-8% noise, it is hidden -> shelve.
Set-Location J:\ShadowZero
$log = "J:\ShadowZero\target\bench\hostdelay307-run.log"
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
$mine = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File\s+J:\\ShadowZero\\bench\\agent-2026-12-07\\host_delay_307\.ps1"?\s*$' -and $_.ProcessId -ne $PID }
if ($mine) { Say "dup guard: another wrapper PID $($mine[0].ProcessId) - exit"; exit 0 }
$model = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
$exe = "J:\ShadowZero\target-dev\release\shadowzero.exe"
Say "wrapper start PID $PID exe: $((Get-Item $exe).LastWriteTime)"
Start-Sleep 90
Park8081
# A-B-B-A: sessions in the order A, B, B, A; two client reps inside each session.
$arms = @(0, 150, 150, 0)
$fail = $false
for ($i = 0; $i -lt 4; $i++) {
  $d = $arms[$i]
  $tag = "ABBA"[$i]
  if (-not (FreePort8091)) { Say "session $tag (delay $d): port 8091 never freed - abort"; $fail = $true; break }
  $srvout = "J:\ShadowZero\target\bench\hostdelay307-srv$i.txt"
  $env:SHADOWZERO_VTIME = "1"
  $env:SHADOWZERO_HOST_DELAY = "$d"
  Say "session $tag (delay $d us): starting capped server 8091"
  $p = Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-ExecutionPolicy", "Bypass", "-File", "J:\ShadowZero\tools\run_capped.ps1",
    "-CapGiB", "44", "-FloorGiB", "3", "-Out", $srvout,
    "-Exe", $exe,
    "-Arguments", ('"serve ' + $model + ' --port 8091 --ctx 65536"')) -PassThru -WindowStyle Hidden
  $up = $false
  for ($k = 0; $k -lt 100; $k++) { Start-Sleep 3; try { if ((Invoke-WebRequest http://127.0.0.1:8091/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) { $up = $true; break } } catch {}
    if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { break } }
  if (-not $up) {
    Say "session $tag : server NOT up - log follows"
    Get-Content $srvout, "$srvout.err" -ErrorAction SilentlyContinue | Select-Object -First 25 | ForEach-Object { Say "  srv: $_" }
    try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
    $fail = $true; break
  }
  for ($r = 1; $r -le 2; $r++) {
    Say "session $tag rep $r : kv_ram_client 8091 60000 2 (greedy)"
    python J:\ShadowZero\tools\kv_ram_client.py 8091 60000 2 2>&1 | Add-Content $log
  }
  try { Invoke-WebRequest http://127.0.0.1:8091/shutdown -Method Post -UseBasicParsing -TimeoutSec 10 | Out-Null } catch {}
  $p.WaitForExit(600000) | Out-Null
  Say "session $tag : server stopped"
}
Say "vtime lines from arm B session 1's err log (host time with the spin):"
Select-String -Path "J:\ShadowZero\target\bench\hostdelay307-srv1.txt.err" -Pattern "^vtime:" -ErrorAction SilentlyContinue | Select-Object -Last 3 | ForEach-Object { Say "  $($_.Line)" }
if (-not $fail) {
  try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/resume -Method Post -UseBasicParsing -TimeoutSec 600 | Out-Null; Say "8081 resumed" } catch { Say "resume FAILED: $_" }
  for ($k = 0; $k -lt 40; $k++) { Start-Sleep 15; try { $s = (Invoke-WebRequest http://127.0.0.1:8081/health -UseBasicParsing -TimeoutSec 3).StatusCode; $st = (Invoke-WebRequest http://127.0.0.1:8081/v1/status -UseBasicParsing -TimeoutSec 3).Content; Say "8081 health $s"; if ($st -match '"busy":false') { break } } catch {} }
}
"$(Get-Date -Format 'HH:mm:ss') wrapperdone" | Add-Content $log
Say "wrapper done"
