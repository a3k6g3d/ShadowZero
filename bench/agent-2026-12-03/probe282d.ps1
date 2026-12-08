# probe282d: same nested Start-Process as ple_ab282, but capture the WRAPPER's own stdout+err.
Set-Location J:\ShadowZero
$srvout = "J:\ShadowZero\target\bench\probe282d-srv.txt"
$wrapout = "J:\ShadowZero\target\bench\probe282d-wrap.txt"
Remove-Item $srvout, "$srvout.err", $wrapout, "$wrapout.err" -ErrorAction SilentlyContinue
$model = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
$p = Start-Process -FilePath "powershell.exe" -ArgumentList @(
  "-ExecutionPolicy", "Bypass", "-File", "J:\ShadowZero\tools\run_capped.ps1",
  "-CapGiB", "44", "-FloorGiB", "3", "-Out", $srvout,
  "-Exe", "J:\ShadowZero\target-dev\release\shadowzero.exe",
  "-Arguments", ('"serve ' + $model + ' --port 8093 --ctx 65536"')) -PassThru -WindowStyle Hidden `
  -RedirectStandardOutput $wrapout -RedirectStandardError "$wrapout.err"
"started wrapper PID $($p.Id)"
for ($k = 0; $k -lt 12; $k++) {
  Start-Sleep 5
  $alive = Get-Process -Id $p.Id -ErrorAction SilentlyContinue
  "t=$(5*($k+1))s wrapper alive: $([bool]$alive)"
  if (-not $alive) { break }
}
"--- srv files ---"
Get-ChildItem $srvout, "$srvout.err" -ErrorAction SilentlyContinue | Select-Object Name, Length | Out-String
"--- srvout head ---"
Get-Content $srvout -TotalCount 10 -ErrorAction SilentlyContinue
"--- wrapper stdout ---"
Get-Content $wrapout -ErrorAction SilentlyContinue
"--- wrapper stderr ---"
Get-Content "$wrapout.err" -ErrorAction SilentlyContinue
try { Invoke-WebRequest http://127.0.0.1:8093/shutdown -Method Post -UseBasicParsing -TimeoutSec 5 | Out-Null; "shutdown 8093 posted" } catch { "no 8093 server" }
Start-Sleep 5
try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch {}
"done"
