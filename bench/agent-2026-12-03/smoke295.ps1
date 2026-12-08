# STATUS 295 smoke: SHADOWZERO_PLE_HOT=1 server on 8091 (target-dev exe), 4-rep prompt, hot file check, resume 8081.
$ErrorActionPreference = "Continue"
Set-Location J:\ShadowZero
$log = "J:\ShadowZero\target\bench\plehot295-smoke.log"
function Say([string]$m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Add-Content $log; Write-Host $m }
Say "pre-park wait 90s"
Start-Sleep 90
try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/park -Method Post -UseBasicParsing -TimeoutSec 300 | Out-Null; Say "8081 parked" } catch { Say "park FAILED: $_" }
$env:SHADOWZERO_PLE_HOT = "1"
$env:SHADOWZERO_PLE_TIME = "1"
$srvout = "J:\ShadowZero\target\bench\plehot295-smoke-srv.txt"
$p = Start-Process -FilePath "powershell.exe" -ArgumentList @(
  "-ExecutionPolicy","Bypass","-File","J:\ShadowZero\tools\run_capped.ps1",
  "-CapGiB","44","-FloorGiB","3","-Out",$srvout,
  "-Exe","J:\ShadowZero\target-dev\release\shadowzero.exe",
  "-Arguments",'"serve J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18 --port 8091 --ctx 65536"') -PassThru -WindowStyle Hidden
$up = $false
for ($k=0; $k -lt 100; $k++) { Start-Sleep 3; try { if ((Invoke-WebRequest http://127.0.0.1:8091/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200) { $up = $true; break } } catch {}; if (-not (Get-Process -Id $p.Id -ErrorAction SilentlyContinue)) { break } }
if (-not $up) { Say "server NOT up - log follows"; Get-Content $srvout,"$srvout.err" -ErrorAction SilentlyContinue | Select-Object -First 25 | ForEach-Object { Say "  srv: $_" }
  try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
  try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/resume -Method Post -UseBasicParsing -TimeoutSec 600 | Out-Null } catch {}
  Say "smokedone FAIL"; exit 1 }
Say "server up"
python bench\agent-2026-12-03\ple_rep_client.py --port 8091 --tag HOTSMOKE --reps 4 2>&1 | ForEach-Object { Say "  cli: $_" }
try { Invoke-WebRequest -Method Post -Uri http://127.0.0.1:8091/shutdown -UseBasicParsing -TimeoutSec 15 | Out-Null } catch { Say "shutdown err: $_" }
Start-Sleep 20
try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
Say "server stopped"
Get-ChildItem J:\Models\Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18\ple_hot_*.bin,"$env:LOCALAPPDATA\ShadowZero\ple-hot\ple_hot_*.bin" -ErrorAction SilentlyContinue | ForEach-Object { Say ("  hotfile: {0} len {1:N0}" -f $_.FullName, $_.Length) }
Say "PLE_TIME lines:"
Get-Content "$srvout.err" -ErrorAction SilentlyContinue | Select-String "PLE_TIME" | Select-Object -First 14 | ForEach-Object { Say "  $_" }
try { Invoke-WebRequest http://127.0.0.1:8081/v1/engine/resume -Method Post -UseBasicParsing -TimeoutSec 600 | Out-Null; Say "8081 resumed" } catch { Say "resume FAILED: $_" }
for ($k=0; $k -lt 40; $k++) { Start-Sleep 15; try { $s = (Invoke-WebRequest http://127.0.0.1:8081/health -UseBasicParsing -TimeoutSec 3).StatusCode; $st = (Invoke-WebRequest http://127.0.0.1:8081/v1/status -UseBasicParsing -TimeoutSec 3).Content; Say "8081 health $s"; if ($st -match '"busy":false') { break } } catch {} }
Say "smokedone"
