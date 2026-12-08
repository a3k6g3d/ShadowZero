# STATUS 295: decoded-row hot tier A/B. First a PRIMING run: a SHADOWZERO_PLE_HOT=1
# server answers the 9538-token prompt once, so the writer flushes the ~98k rows that
# pass into ple_hot_<fp>.bin on disk. Then X-B-B-X x2 fresh-server cold first-prompt
# sessions: X = hot tier OFF (plain), B = hot tier ON reading the primed file.
# Only the FIRST prompt of each fresh server counts (ple_ab285_client.py, one prompt).
param([int]$Rounds = 2)
Set-Location J:\ShadowZero
$log = "J:\ShadowZero\target\bench\plehot295-run.log"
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
function StartSrv([bool]$hot) {
  $env:SHADOWZERO_PLE_HOT = if ($hot) { "1" } else { "" }
  $script:envHot = $hot
}
$mine = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_hot295\.ps1' -and $_.ProcessId -ne $PID }
if ($mine) { Say "dup guard: another ple_hot295 running ($($mine.ProcessId)) - exit"; exit 1 }
$model = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
$exe = "J:\ShadowZero\target-dev\release\shadowzero.exe"
Say "wrapper start PID $PID rounds $Rounds exe: $((Get-Item $exe).LastWriteTime)"
Start-Sleep 90
function RunSession([string]$arm, [int]$i) {
  for ($try = 1; $try -le 2; $try++) {
    Park8081
    if (-not (FreePort8091)) { Say "session $arm ($i) try $try : port 8091 never freed - skip session"; return }
    $srvout = "J:\ShadowZero\target\bench\plehot295-srv-$i.txt"
    $hot = ($arm -ne "X")
    $env:SHADOWZERO_PLE_HOT = if ($hot) { "1" } else { "0" }
    Say "session $arm ($i) try $try : starting capped server 8091 hot=$hot"
    $p = Start-Process -FilePath "powershell.exe" -ArgumentList @(
      "-ExecutionPolicy", "Bypass", "-File", "J:\ShadowZero\tools\run_capped.ps1",
      "-CapGiB", "44", "-FloorGiB", "3", "-Out", $srvout,
      "-Exe", $exe,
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
    Say "session $arm ($i) : ONE cold 9538-tok prompt"
    python J:\ShadowZero\bench\agent-2026-12-03\ple_ab285_client.py --port 8091 --tag "H${arm}${i}" 2>&1 | Add-Content $log
    try { Invoke-WebRequest http://127.0.0.1:8091/shutdown -Method Post -UseBasicParsing -TimeoutSec 10 | Out-Null } catch {}
    $p.WaitForExit(600000) | Out-Null
    Say "session $arm ($i) : server stopped"
    break
  }
}
# Priming run: hot=1 answers the prompt once so the rows land on disk.
RunSession "P" 0
$hf = Get-ChildItem "$model\ple_hot_*.bin", "$env:LOCALAPPDATA\ShadowZero\ple-hot\ple_hot_*.bin" -ErrorAction SilentlyContinue | Sort-Object Length -Descending | Select-Object -First 1
if ($hf) { Say "hot file now: $($hf.FullName) $([math]::Round($hf.Length/1GB, 2)) GiB" } else { Say "NO hot file found after priming run" }
$arms = @()
for ($r = 0; $r -lt $Rounds; $r++) { $arms += @("X", "B", "B", "X") }
foreach ($i in 1..($arms.Count)) { RunSession $arms[$i - 1] $i }
$hf = Get-ChildItem "$model\ple_hot_*.bin", "$env:LOCALAPPDATA\ShadowZero\ple-hot\ple_hot_*.bin" -ErrorAction SilentlyContinue | Sort-Object Length -Descending | Select-Object -First 1
if ($hf) { Say "hot file end: $($hf.FullName) $([math]::Round($hf.Length/1GB, 2)) GiB" }
try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/resume -Method Post -UseBasicParsing -TimeoutSec 600 | Out-Null; Say "8081 resumed" } catch { Say "resume FAILED: $_" }
for ($k = 0; $k -lt 40; $k++) { Start-Sleep 15; try { $s = (Invoke-WebRequest http://127.0.0.1:8081/health -UseBasicParsing -TimeoutSec 3).StatusCode; $st = (Invoke-WebRequest http://127.0.0.1:8081/v1/status -UseBasicParsing -TimeoutSec 3).Content; Say "8081 health $s state loaded"; if ($st -match '"busy":false') { break } } catch {} }
"$(Get-Date -Format 'HH:mm:ss') wrapperdone" | Add-Content $log
Say "wrapper done"
