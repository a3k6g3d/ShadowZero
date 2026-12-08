# STATUS 310 step 1: nsys capture of the PROMPT path (3 x ~28k-char prompts, tools/nsys_prompt_client.py)
# on a fresh capped 8095 server, to answer STATUS 309's open question: why the engine's staged H2D expert
# copies reach only about half the raw pinned rate (19 GB/s vs 28). Runs detached via scheduled task;
# parks 8081 for the whole run (~30 min), runs nsys stats while still parked, resumes at the end.
$ErrorActionPreference = 'Continue'
$log = 'J:\ShadowZero\target\bench\copy310-run.log'
function Say($m) { Add-Content -Path $log -Value ("{0:HH:mm:ss} {1}" -f (Get-Date), $m) }
Say 'wrapper start'

# dup guard: only another instance of THIS script counts
$self = $PID
$mine = @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object {
    $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-07\\copy310_capture\.ps1"?\s*$' -and $_.ProcessId -ne $self })
if ($mine.Count -gt 0) { Say "dup guard: another instance pid $($mine[0].ProcessId)"; exit 0 }

$sp = $env:TEMP
$Tag = 'copy310'
Remove-Item "$sp\nsys_$Tag.done", "$sp\nsys_$Tag.out", "$sp\nsys_$Tag.err", "$sp\nsys_$Tag.client.txt", 'J:\ShadowZero\bench\nsys-copy310.nsys-rep' -ErrorAction SilentlyContinue

# wait for the launching step to end: every chat turn auto-resumes parked 8081 (engine.rs:456)
Say 'waiting 90 s for the launching step to end before parking'
Start-Sleep 90

try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8081/v1/engine/park' -TimeoutSec 600 | Out-Null; Say '8081 parked' } catch { Say "park err: $_" }

# free port 8095 if something is still on it
for ($i = 0; $i -lt 20; $i++) {
    $c = Get-NetTCPConnection -LocalPort 8095 -State Listen -ErrorAction SilentlyContinue
    if (-not $c) { break }
    foreach ($x in $c) { try { Stop-Process -Id $x.OwningProcess -Force -ErrorAction Stop; Say "killed $($x.OwningProcess) on 8095" } catch {} }
    Start-Sleep -Seconds 3
}

Say 'launching nsys-captured server on 8095 via tools\nsys_decode_capture.ps1'
& J:\ShadowZero\tools\nsys_decode_capture.ps1 -Tag $Tag -Model 'J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18' -Client 'J:\ShadowZero\tools\nsys_prompt_client.py' -CapGiB 44 -FloorGiB 3 2>&1 | ForEach-Object { Say "cap: $_" }

$ok = $false
for ($i = 0; $i -lt 90; $i++) {
    if (Test-Path "$sp\nsys_$Tag.done") { $ok = $true; break }
    Start-Sleep 10
}
Say "capture done marker: $ok"

if ($ok) {
    $rep = 'J:\ShadowZero\bench\nsys-copy310.nsys-rep'
    $stats = 'J:\ShadowZero\target\bench\copy310-stats.txt'
    Remove-Item $stats -ErrorAction SilentlyContinue
    $nsys = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe'
    Say 'running nsys stats (cuda_gpu_mem_time_sum, cuda_gpu_mem_size_sum, cuda_gpu_kern_sum) while 8081 still parked'
    & $nsys stats --report cuda_gpu_mem_time_sum --report cuda_gpu_mem_size_sum --report cuda_gpu_kern_sum --format csv --output $rep $rep 2>&1 | Out-File -Append -Encoding ascii $stats
    Say "stats exit $LASTEXITCODE"
    if (Test-Path "$rep.sqlite") { Say "sqlite present $((Get-Item "$rep.sqlite").Length) B" }
    if (Test-Path $stats) { Say ("stats file {0} B" -f (Get-Item $stats).Length) } else { Say 'MISSING stats file' }
}

Say 'resuming 8081'
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8081/v1/engine/resume' -TimeoutSec 120 | Out-Null } catch { Say "resume err: $_" }
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Seconds 15
    try { $s = Invoke-RestMethod -Uri 'http://127.0.0.1:8081/v1/status' -TimeoutSec 10; if ($s.state -ne 'parked') { Say "8081 state: $($s.state)"; break } } catch {}
}
Say 'wrapperdone'
