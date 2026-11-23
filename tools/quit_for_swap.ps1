# Graceful quit so tools/swap_and_relaunch.ps1 can swap the exes.
# Order matters: the tray app (shadowzero-ui) RESPAWNS the engine when it finds port 8081
# dead (open_chat -> start_server), so the engine must go first, then the tray app.
$log = 'J:\ShadowZero\target\quit.log'
"quit started $(Get-Date)" | Out-File $log

# give the assistant time to finish its reply before the engine goes away
Start-Sleep -Seconds 45
"pre-delay done $(Get-Date)" | Out-File $log -Append

# 1) graceful engine shutdown (POST /shutdown -> process::exit(0) after 200 ms)
try {
    $resp = Invoke-WebRequest -Uri 'http://127.0.0.1:8081/shutdown' -Method Post -TimeoutSec 10 -UseBasicParsing
    "engine /shutdown answered: $($resp.StatusCode)" | Out-File $log -Append
} catch {
    "engine /shutdown request failed: $($_.Exception.Message)" | Out-File $log -Append
}

# 2) wait for the engine to leave, then force it if it is stubborn
$deadline = (Get-Date).AddSeconds(90)
while ((Get-Date) -lt $deadline) {
    if (-not (Get-Process shadowzero -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Seconds 1
}
if (Get-Process shadowzero -ErrorAction SilentlyContinue) {
    Stop-Process -Name shadowzero -Force -ErrorAction SilentlyContinue
    "engine force-killed $(Get-Date)" | Out-File $log -Append
    Start-Sleep -Seconds 2
}
"engine gone: $(-not (Get-Process shadowzero -ErrorAction SilentlyContinue))" | Out-File $log -Append

# 3) tray app last (window close only hides it to tray, so it has to be terminated)
Stop-Process -Name shadowzero-ui -Force -ErrorAction SilentlyContinue
"tray app terminated $(Get-Date)" | Out-File $log -Append
"remaining procs: $(@(Get-Process shadowzero, shadowzero-ui -ErrorAction SilentlyContinue).Count)" | Out-File $log -Append
"quit script done $(Get-Date)" | Out-File $log -Append
