# rebuild_restart.ps1 - rebuild ShadowZero's release binaries and restart the live server (port 8081).
# WHY A SCRIPT: cargo cannot overwrite target\release\shadowzero.exe while the server runs (Windows
# locks the exe), and the server must come back through shadowzero-ui.exe, which reads the flags from
# %APPDATA%\ShadowZero\desktop.json and spawns the server itself. Run when Shadow is NOT mid-reply:
# this restarts the engine Shadow runs on (chats survive - they are snapshotted on disk).
# Usage:  powershell -ExecutionPolicy Bypass -File J:\ShadowZero\tools\rebuild_restart.ps1 [-DryRun]
$ErrorActionPreference = "Stop"
Set-Location J:\ShadowZero
$DryRun = [bool]$args[0]

function Say($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format HH:mm:ss), $m) }
function ExeInfo($p) { if (Test-Path $p) { $i = Get-Item $p; "{0} {1} ({2} B)" -f $p, $i.LastWriteTime, $i.Length } else { "$p MISSING" } }

Say "before: $(ExeInfo target\release\shadowzero.exe)"
Say "HEAD:   $(git rev-parse --short HEAD)"
if ($DryRun) { Say "DRY RUN - no build, no restart"; exit 0 }

# 1) stop the launcher first (it would otherwise respawn the server mid-build), then the server itself
$ui = Get-Process shadowzero-ui -ErrorAction SilentlyContinue
if ($ui) { Say "stopping shadowzero-ui (PID $($ui.Id))"; $ui | Stop-Process -Force; Start-Sleep 2 }
try { Invoke-WebRequest http://127.0.0.1:8081/shutdown -Method Post -UseBasicParsing -TimeoutSec 10 | Out-Null; Say "POST /shutdown ok" }
catch { Say "no server answered /shutdown ($($_.Exception.Message))" }
$sv = Get-Process shadowzero -ErrorAction SilentlyContinue
if ($sv) { $sv | Stop-Process -Force -ErrorAction SilentlyContinue }
for ($k = 0; $k -lt 24; $k++) { Start-Sleep 5; if (-not (Get-Process shadowzero -ErrorAction SilentlyContinue)) { break } }
if (Get-Process shadowzero -ErrorAction SilentlyContinue) { Say "ERROR: server still running - abort (nothing rebuilt)"; exit 1 }
Say "server stopped"

# 2) build (the whole workspace is the build; kernels compile at run time, not here)
Say "cargo build --release starting"
# cargo prints its progress on stderr; with "Stop" Windows PowerShell 5.1 turns each of those lines into a terminating error, so relax it for the build
$ErrorActionPreference = "Continue"
cargo build --release 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath target\bench\rebuild.log | Select-Object -Last 30
$buildExit = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($buildExit -ne 0) {
    Say "BUILD FAILED (exit $buildExit) - old binaries kept, restarting the old server"
    Start-Process J:\ShadowZero\target\release\shadowzero-ui.exe -WindowStyle Hidden
    exit 1
}
Say "after:  $(ExeInfo target\release\shadowzero.exe)"

# 3) restart through the launcher (it starts the server with the desktop.json flags)
Start-Process J:\ShadowZero\target\release\shadowzero-ui.exe -WindowStyle Hidden
Say "launcher started - waiting for the model to load (can take minutes)"
$up = $false
for ($k = 0; $k -lt 60; $k++) {
    Start-Sleep 15
    try { if ((Invoke-WebRequest http://127.0.0.1:8081/health -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200) { $up = $true; break } } catch {}
}
if (-not $up) { Say "ERROR: 8081 never came up in 15 min - check %APPDATA%\ShadowZero\shadowzero-console.log"; exit 1 }
Say "8081 health 200"

# 4) wait until the load finished (busy:false), then smoke-test one short completion
for ($k = 0; $k -lt 20; $k++) {
    Start-Sleep 10
    try { $st = (Invoke-WebRequest http://127.0.0.1:8081/v1/status -UseBasicParsing -TimeoutSec 5).Content; if ($st -match '"busy":false') { break } } catch {}
}
$body = @{ model = "default"; messages = @(@{ role = "user"; content = "Reply with exactly one word: the capital of France is" }); max_tokens = 64; temperature = 0; stream = $false } | ConvertTo-Json -Depth 5
try {
    $r = Invoke-WebRequest -Uri http://127.0.0.1:8081/v1/chat/completions -Method Post -Body $body -ContentType "application/json" -UseBasicParsing -TimeoutSec 120
    $j = $r.Content | ConvertFrom-Json
    Say "smoke OK: prompt $($j.usage.prompt_tokens) tok @ $([math]::Round($j.timings.prompt_per_second,1)) t/s, decode @ $([math]::Round($j.timings.predicted_per_second,1)) t/s"
} catch { Say "smoke FAILED: $($_.Exception.Message)"; exit 1 }
Say "DONE - server running the new binaries"
