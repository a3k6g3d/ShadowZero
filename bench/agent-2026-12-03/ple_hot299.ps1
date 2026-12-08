# STATUS 299 CLEAN re-run of the 298 measurements with equal-RAM arms:
#  A) tier survives server exit: S1 cold prompt tier-ON, shutdown, WAIT for RAM to
#     recover (298's S2 confounded: restart ran with RAM tier 0 GiB), restart, S2.
#  B) multi-turn gather A/B arms ON-X-X-ON (A-B-B-A), WAIT for equal free RAM before
#     every server (298's X1 confounded: RAM tier 20 GiB vs 32 GiB).
# Fidelity (needle + long_agree) already done in 298 - not repeated here.
param()
Set-Location J:\ShadowZero
$log = "J:\ShadowZero\target\bench\plehot299-run.log"
function Say([string]$m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Add-Content $log; Write-Host $m }
function Park8081 { try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/park -Method Post -UseBasicParsing -TimeoutSec 300 | Out-Null; Say "8081 parked" } catch { Say "park FAILED: $_" } }
function FreeRamGiB { $os = Get-CimInstance Win32_OperatingSystem; return [math]::Round($os.FreePhysicalMemory/1MB, 1) }
# Wait until at least $min GiB free (the killed server's pinned expert tier takes
# ~1-2 min to be released after exit; 298 skipped this and got a starved restart).
function WaitFreeRam([double]$min, [string]$who) {
  for ($k = 0; $k -lt 40; $k++) {
    $f = FreeRamGiB
    if ($f -ge $min) { Say "$who : free RAM $f GiB >= $min - go"; return $true }
    Say "$who : free RAM $f GiB < $min - waiting"; Start-Sleep 15
  }
  Say "$who : free RAM still $(FreeRamGiB) GiB after 10 min - proceeding anyway"
  return $false
}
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
$mine = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_hot299\.ps1' -and $_.ProcessId -ne $PID }
if ($mine) { Say "dup guard: another ple_hot299 running ($($mine.ProcessId)) - exit"; exit 1 }
$model = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
$exe = "J:\ShadowZero\target-dev\release\shadowzero.exe"
$hf = Get-ChildItem "$model\ple_hot_*.bin" -ErrorAction SilentlyContinue | Sort-Object Length -Descending | Select-Object -First 1
if ($hf) { Say "hot file at start: $($hf.FullName) $($hf.Length) B mtime $($hf.LastWriteTime)" } else { Say "NO hot file at start" }
Say "wrapper start PID $PID exe: $((Get-Item $exe).LastWriteTime)"
Start-Sleep 90

function StartServer([string]$arm, [string]$srvout) {
  # $env is inherited by the child powershell -> run_capped -> shadowzero.
  if ($arm -eq "X") { $env:SHADOWZERO_PLE_HOT = "0" } else { $env:SHADOWZERO_PLE_HOT = $null }
  $p = Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-ExecutionPolicy", "Bypass", "-File", "J:\ShadowZero\tools\run_capped.ps1",
    "-CapGiB", "44", "-FloorGiB", "3", "-Out", $srvout,
    "-Exe", $exe,
    "-Arguments", ('"serve ' + $model + ' --port 8091 --ctx 65536"')) -PassThru -WindowStyle Hidden
  for ($k = 0; $k -lt 100; $k++) { Start-Sleep 3; try { if ((Invoke-WebRequest http://127.0.0.1:8091/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) { return $p } } catch {}
    if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { return $null } }
  return $p  # caller decides: still not up but process alive = slow load, keep waiting below
}
function WaitUp($p, [string]$srvout) {
  for ($k = 0; $k -lt 40; $k++) { Start-Sleep 5; try { if ((Invoke-WebRequest http://127.0.0.1:8091/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) { return $true } } catch {}
    if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { break } }
  return $false
}
function StopServer($p) {
  try { Invoke-WebRequest http://127.0.0.1:8091/shutdown -Method Post -UseBasicParsing -TimeoutSec 10 | Out-Null } catch {}
  $p.WaitForExit(600000) | Out-Null
  Start-Sleep 20   # let the process fully tear down before the RAM check
}

# ---------- A) survives server exit, clean ----------
for ($try = 1; $try -le 2; $try++) {
  Park8081
  if (-not (FreePort8091)) { Say "A try $try : port never freed - skip"; break }
  if (-not (WaitFreeRam 30 "A-S1")) { continue }
  $p = StartServer "ON" "J:\ShadowZero\target\bench\plehot299-srv-A.txt"
  if ($p -and -not (WaitUp $p "A")) { Say "A try $try : server not up"; Get-Content "J:\ShadowZero\target\bench\plehot299-srv-A.txt" -ErrorAction SilentlyContinue | Select-Object -First 20 | ForEach-Object { Say "  srv: $_" }; try { Stop-Process -Id $p.Id -Force } catch {}; continue }
  if (-not $p) { Say "A try $try : server died - retry"; continue }
  Say "A : S1 cold prompt tier-ON"
  python J:\ShadowZero\bench\agent-2026-12-03\ple_ab285_client.py --port 8091 --tag "299S1" 2>&1 | Add-Content $log
  StopServer $p
  Say "A : server exited; hot file now:"
  $hf = Get-ChildItem "$model\ple_hot_*.bin" -ErrorAction SilentlyContinue | Sort-Object Length -Descending | Select-Object -First 1
  if ($hf) { Say "A : hot file $($hf.Length) B mtime $($hf.LastWriteTime)" }
  if (-not (WaitFreeRam 30 "A-S2")) { Say "A : restart skipped (RAM never recovered)" }
  else {
    $p = StartServer "ON" "J:\ShadowZero\target\bench\plehot299-srv-A2.txt"
    if ($p -and -not (WaitUp $p "A2")) { Say "A : restart not up - S2 skipped"; try { Stop-Process -Id $p.Id -Force } catch {} }
    elseif ($p) {
      Say "A : S2 prompt after exit+restart"
      python J:\ShadowZero\bench\agent-2026-12-03\ple_ab285_client.py --port 8091 --tag "299S2" 2>&1 | Add-Content $log
      StopServer $p
    }
  }
  break
}

# ---------- B) multi-turn gather A/B (A-B-B-A), equal-RAM arms ----------
$arms = @("ON", "X", "X", "ON")
for ($i = 0; $i -lt 4; $i++) {
  $arm = $arms[$i]
  for ($try = 1; $try -le 2; $try++) {
    Park8081
    if (-not (FreePort8091)) { Say "B-$arm ($i) try $try : port never freed - skip"; break }
    if (-not (WaitFreeRam 30 "B-$arm-$i")) { continue }
    $p = StartServer $arm "J:\ShadowZero\target\bench\plehot299-srv-B$i.txt"
    if ($p -and -not (WaitUp $p $i)) { Say "B-$arm ($i) try $try : not up"; try { Stop-Process -Id $p.Id -Force } catch {}; continue }
    if (-not $p) { Say "B-$arm ($i) try $try : died - retry"; continue }
    Say "B-$arm ($i) : 6-turn growing session"
    python J:\ShadowZero\bench\agent-2026-12-03\ple_turn_client.py --port 8091 --tag "299$arm$i" 2>&1 | Add-Content $log
    StopServer $p
    Say "B-$arm ($i) : done"
    break
  }
}

$hf = Get-ChildItem "$model\ple_hot_*.bin" -ErrorAction SilentlyContinue | Sort-Object Length -Descending | Select-Object -First 1
if ($hf) { Say "hot file end: $($hf.Length) B mtime $($hf.LastWriteTime)" }
try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/resume -Method Post -UseBasicParsing -TimeoutSec 600 | Out-Null; Say "8081 resumed" } catch { Say "resume FAILED: $_" }
for ($k = 0; $k -lt 40; $k++) { Start-Sleep 15; try { $s = (Invoke-WebRequest http://127.0.0.1:8081/health -UseBasicParsing -TimeoutSec 3).StatusCode; $st = (Invoke-WebRequest http://127.0.0.1:8081/v1/status -UseBasicParsing -TimeoutSec 3).Content; Say "8081 health $s"; if ($st -match '"busy":false') { break } } catch {} }
"$(Get-Date -Format 'HH:mm:ss') wrapperdone" | Add-Content $log
Say "wrapper done"
