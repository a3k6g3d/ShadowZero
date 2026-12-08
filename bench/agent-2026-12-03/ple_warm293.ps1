# STATUS 293: pre-touch/keep-hot A/B (vLLM's recipe: read the ngram file once after the
# server has started, before the first request).  ONE fresh server load per session, ONE
# cold 9538-token prompt.  A = prompt straight away (cold OS cache); B = warm293.py reads
# the whole 24.4 GiB ngram file first, then the same prompt.  Sessions A-B-B-A x2.
# Same code both arms (target-dev exe with 284+285) - only the pre-touch differs.
param([int]$Rounds = 2)
Set-Location J:\ShadowZero
$log = "J:\ShadowZero\target\bench\plewarm293-run.log"
function Say([string]$m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Add-Content $log; Write-Host $m }
function Park8081 { try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/park -Method Post -UseBasicParsing -TimeoutSec 300 | Out-Null; Say "8081 parked" } catch { Say "park FAILED: $_" } }
$mine = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-03\\ple_warm293\.ps1' -and $_.ProcessId -ne $PID }
if ($mine) { Say "dup guard: another ple_warm293 running ($($mine.ProcessId)) - exit"; exit 1 }
$model = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
Say "wrapper start PID $PID rounds $Rounds exe: $((Get-Item J:\ShadowZero\target-dev\release\shadowzero.exe).LastWriteTime)"
Start-Sleep 90
$arms = @()
for ($r = 0; $r -lt $Rounds; $r++) { $arms += @("A", "B", "B", "A") }
foreach ($i in 0..($arms.Count - 1)) {
  $arm = $arms[$i]
  for ($try = 1; $try -le 2; $try++) {
    Park8081
    $srvout = "J:\ShadowZero\target\bench\plewarm293-srv-$i.txt"
    Say "session $arm ($i) try $try : starting capped server 8091"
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
    if ($arm -eq "B") {
      Say "session B ($i) : pre-touching the whole 24.4 GiB ngram file (warm293.py)"
      python J:\ShadowZero\bench\agent-2026-12-03\warm293.py 2>&1 | Add-Content $log
    }
    Say "session $arm ($i) : ONE cold 9538-tok prompt"
    python J:\ShadowZero\bench\agent-2026-12-03\ple_ab285_client.py --port 8091 --tag "W${arm}${i}" 2>&1 | Add-Content $log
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
