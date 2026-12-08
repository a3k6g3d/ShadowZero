# STATUS 311: capture a HEAVY routing log + cache dump from ONE capped 8091 session
# (SHADOWZERO_ROUTE_LOG + SHADOWZERO_CACHE_DUMP) with tools\kv_ram_client.py 60000-char prompts
# (production-like traffic) for the offline cache_sim policy test. 308's light trace was too small.
# Runs detached via scheduled task; parks 8081, re-parks it before every client run, resumes at the end.
$ErrorActionPreference = 'Continue'
$log = 'J:\ShadowZero\target\bench\route311-run.log'
function Say($m) { Add-Content -Path $log -Value ("{0:HH:mm:ss} {1}" -f (Get-Date), $m) }
Say 'wrapper start'

# dup guard: only another instance of THIS script counts (anchored at the end of the cmdline)
$self = $PID
$mine = @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object {
    $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-07\\route_capture_311\.ps1"?\s*$' -and $_.ProcessId -ne $self })
if ($mine.Count -gt 0) { Say "dup guard: another instance pid $($mine[0].ProcessId)"; exit 0 }

Say 'parking 8081'
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8081/v1/engine/park' -TimeoutSec 600 | Out-Null } catch { Say "park err: $_" }
Say 'parked'

# free port 8091 if something is still on it
function FreePort8091 {
    for ($i = 0; $i -lt 20; $i++) {
        $c = Get-NetTCPConnection -LocalPort 8091 -State Listen -ErrorAction SilentlyContinue
        if (-not $c) { return $true }
        foreach ($x in $c) { try { Stop-Process -Id $x.OwningProcess -Force -ErrorAction Stop; Say "killed $($x.OwningProcess) on 8091" } catch {} }
        Start-Sleep -Seconds 3
    }
    return $false
}
if (-not (FreePort8091)) { Say 'port 8091 never freed'; Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8081/v1/engine/resume' -TimeoutSec 120 | Out-Null; exit 1 }

$exe = 'J:\ShadowZero\target-dev\release\shadowzero.exe'
Say ("exe stamp: {0} {1} B" -f (Get-Item $exe).LastWriteTime, (Get-Item $exe).Length)

$env:SHADOWZERO_ROUTE_LOG = 'J:\ShadowZero\target\bench\route311.log.bin'
$env:SHADOWZERO_CACHE_DUMP = 'J:\ShadowZero\target\bench\route311.dump.txt'
Remove-Item $env:SHADOWZERO_ROUTE_LOG, $env:SHADOWZERO_CACHE_DUMP -ErrorAction SilentlyContinue

$proc = Start-Process -FilePath 'powershell.exe' -ArgumentList @(
    '-ExecutionPolicy','Bypass','-File','J:\ShadowZero\tools\run_capped.ps1',
    '-CapGiB','44','-FloorGiB','2','-Out','J:\ShadowZero\target\bench\route311-srv.txt',
    '-Exe',$exe,
    '-Arguments','"serve J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18 --port 8091 --ctx 65536 --ram-tier-gib 0 --ram-floor-gib 3"'
) -PassThru -WindowStyle Hidden -RedirectStandardOutput 'J:\ShadowZero\target\bench\route311-cap.txt' -RedirectStandardError 'J:\ShadowZero\target\bench\route311-cap.txt.err'
Say "server launched pid $($proc.Id) via run_capped"

$ready = $false
for ($i = 0; $i -lt 100; $i++) {
    Start-Sleep -Seconds 3
    if ($proc.HasExited) { Say "server process gone (exit $($proc.ExitCode))"; break }
    try { $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8091/health' -TimeoutSec 5; if ($h.status -eq 'ok') { $ready = $true; break } } catch {}
}
if (-not $ready) { Say 'server never became healthy'; try { $proc.Kill() } catch {}; Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8081/v1/engine/resume' -TimeoutSec 120 | Out-Null; exit 1 }
Say 'server healthy on 8091'

# re-park 8081: any chat request (including this chat's own turns) auto-resumes it (engine.rs:456)
# and refilling its ~28 GiB pinned tier starves the machine's free RAM
function Park8081 { try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8081/v1/engine/park' -TimeoutSec 600 | Out-Null; Say '8081 parked again' } catch { Say "re-park err: $_" } }
Say 'client run 1 (kv_ram_client 8091 60000 2)'
Park8081
python J:\ShadowZero\tools\kv_ram_client.py 8091 60000 2 *>> $log
Say 'client run 2 (kv_ram_client 8091 60000 2)'
Park8081
python J:\ShadowZero\tools\kv_ram_client.py 8091 60000 2 *>> $log

Say 'parking 8091 (drop(sess) runs GpuSession::Drop = the route log; /shutdown alone is process::exit and skips destructors)'
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8091/v1/engine/park' -TimeoutSec 120 | Out-Null } catch { Say "park 8091 err: $_" }
Start-Sleep -Seconds 5
Say 'shutting server down (route log + cache dump written on session drop)'
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8091/shutdown' -TimeoutSec 30 | Out-Null } catch { Say "shutdown err: $_" }
$null = $proc.WaitForExit(600000)
Say "server exited"

foreach ($f in @($env:SHADOWZERO_ROUTE_LOG, $env:SHADOWZERO_CACHE_DUMP)) {
    if (Test-Path $f) { Say ("artifact {0} {1} B" -f $f, (Get-Item $f).Length) } else { Say "MISSING artifact $f" }
}

Say 'resuming 8081'
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8081/v1/engine/resume' -TimeoutSec 120 | Out-Null
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Seconds 15
    try { $s = Invoke-RestMethod -Uri 'http://127.0.0.1:8081/' -TimeoutSec 10; if (-not $s.busy) { Say '8081 idle'; break } } catch {}
}
Say 'wrapperdone'
