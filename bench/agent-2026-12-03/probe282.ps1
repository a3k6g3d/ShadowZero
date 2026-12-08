# Reproduce the ple_ab282 arm server-start exactly, from an interactive shell, and capture the error.
Set-Location J:\ShadowZero
$srvout = "J:\ShadowZero\target\bench\probe282-srv.txt"
Remove-Item $srvout, "$srvout.err" -ErrorAction SilentlyContinue
$model = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
$ErrorActionPreference = 'Continue'
try {
  $p = Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-ExecutionPolicy", "Bypass", "-File", "J:\ShadowZero\tools\run_capped.ps1",
    "-CapGiB", "44", "-FloorGiB", "3", "-Out", $srvout,
    "-Exe", "J:\ShadowZero\target-dev\release\shadowzero.exe",
    "-Arguments", "serve $model --port 8093 --ctx 65536") -PassThru -WindowStyle Hidden
  "started wrapper PID $($p.Id)"
} catch { "Start-Process THREW: $_" }
Start-Sleep 10
$alive = Get-Process -Id $p.Id -ErrorAction SilentlyContinue
if ($alive) { "wrapper alive after 10 s" } else { "wrapper GONE after 10 s" }
"--- files ---"
Get-ChildItem $srvout, "$srvout.err" -ErrorAction SilentlyContinue | Select-Object Name, Length
"--- srvout head ---"
Get-Content $srvout -TotalCount 15 -ErrorAction SilentlyContinue
"--- err head ---"
Get-Content "$srvout.err" -TotalCount 15 -ErrorAction SilentlyContinue
# stop the test server if it came up
try { Invoke-WebRequest http://127.0.0.1:8093/shutdown -Method Post -UseBasicParsing -TimeoutSec 5 | Out-Null; "shutdown 8093 posted" } catch { "no 8093 server: $_" }
Start-Sleep 5
try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
"done"
