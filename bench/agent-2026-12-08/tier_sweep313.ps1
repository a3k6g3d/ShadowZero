# STATUS 313: RAM-tier SIZE sweep on the bench server. 8 arms, two interleaved
# passes (0,8,16,24 then 24,16,8,0) so OS-file-cache warmth cannot favour one
# size. Fresh capped server per arm (run_capped -CapGiB 44 -FloorGiB 2,
# --ctx 65536 --ram-floor-gib 3), same traffic as 311/312 (kv_ram_client
# 60000 2 twice), /v1/status TIERS+DECODE logged per arm. The first tier-16
# arm also captures the routing trace (SHADOWZERO_ROUTE_LOG/CACHE_DUMP) WITH
# the RAM tier populated - closes the 311 caveat. 8081 parked, re-parked
# before every client run, resumed at the end. Runs detached via scheduled task.
$ErrorActionPreference = 'Continue'
$log = 'J:\ShadowZero\target\bench\route313-run.log'
function Say($m) { Add-Content -Path $log -Value ("{0:HH:mm:ss} {1}" -f (Get-Date), $m) }
Say 'wrapper start'

$self = $PID
$mine = @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object {
    $_.CommandLine -match '-File J:\\ShadowZero\\bench\\agent-2026-12-08\\tier_sweep313\.ps1"?\s*$' -and $_.ProcessId -ne $self })
if ($mine.Count -gt 0) { Say "dup guard: another instance pid $($mine[0].ProcessId)"; exit 0 }

Say 'parking 8081'
try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8081/v1/engine/park' -TimeoutSec 600 | Out-Null } catch { Say "park err: $_" }
Say 'parked'

function FreePort8091 {
    for ($i = 0; $i -lt 20; $i++) {
        $c = Get-NetTCPConnection -LocalPort 8091 -State Listen -ErrorAction SilentlyContinue
        if (-not $c) { return $true }
        foreach ($x in $c) { try { Stop-Process -Id $x.OwningProcess -Force -ErrorAction Stop; Say "killed $($x.OwningProcess) on 8091" } catch {} }
        Start-Sleep -Seconds 3
    }
    return $false
}

$exe = 'J:\ShadowZero\target-dev\release\shadowzero.exe'
Say ("exe stamp: {0} {1} B" -f (Get-Item $exe).LastWriteTime, (Get-Item $exe).Length)

function Park8081 { try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8081/v1/engine/park' -TimeoutSec 600 | Out-Null; Say '8081 parked again' } catch { Say "re-park err: $_" } }

function RunArm($name, $tier, $trace) {
    if ($trace) {
        $env:SHADOWZERO_ROUTE_LOG = 'J:\ShadowZero\target\bench\route313.log.bin'
        $env:SHADOWZERO_CACHE_DUMP = 'J:\ShadowZero\target\bench\route313.dump.txt'
    } else {
        Remove-Item env:SHADOWZERO_ROUTE_LOG -ErrorAction SilentlyContinue
        Remove-Item env:SHADOWZERO_CACHE_DUMP -ErrorAction SilentlyContinue
    }
    if (-not (FreePort8091)) { Say "$name : port 8091 never freed"; return }
    $srvargs = "serve J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18 --port 8091 --ctx 65536 --ram-tier-gib $tier --ram-floor-gib 3"
    $proc = Start-Process -FilePath 'powershell.exe' -ArgumentList @(
        '-ExecutionPolicy','Bypass','-File','J:\ShadowZero\tools\run_capped.ps1',
        '-CapGiB','44','-FloorGiB','2','-Out',"J:\ShadowZero\target\bench\route313-$name-srv.txt",
        '-Exe',$exe,
        '-Arguments',"`"$srvargs`""
    ) -PassThru -WindowStyle Hidden -RedirectStandardOutput "J:\ShadowZero\target\bench\route313-$name-cap.txt" -RedirectStandardError "J:\ShadowZero\target\bench\route313-$name-cap.txt.err"
    Say "$name : server launched pid $($proc.Id) tier $tier via run_capped"
    $ready = $false
    for ($i = 0; $i -lt 100; $i++) {
        Start-Sleep -Seconds 3
        if ($proc.HasExited) { Say "$name : server process gone (exit $($proc.ExitCode))"; break }
        try { $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8091/health' -TimeoutSec 5; if ($h.status -eq 'ok') { $ready = $true; break } } catch {}
    }
    if (-not $ready) { Say "$name : server never became healthy"; try { $proc.Kill() } catch {}; return }
    Say "$name : server healthy on 8091"
    Say "$name : client run 1"
    Park8081
    python J:\ShadowZero\tools\kv_ram_client.py 8091 60000 2 *>> $log
    Say "$name : client run 2"
    Park8081
    python J:\ShadowZero\tools\kv_ram_client.py 8091 60000 2 *>> $log
    try { $s = Invoke-RestMethod -Uri 'http://127.0.0.1:8091/v1/status' -TimeoutSec 15; Say "$name : TIERS $($s.tiers)"; Say "$name : DECODE $($s.decode_tokens_per_second) tok/s busy=$($s.busy)" } catch { Say "$name : status err: $_" }
    Say "$name : parking 8091 then shutting down"
    try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8091/v1/engine/park' -TimeoutSec 120 | Out-Null } catch { Say "$name : park 8091 err: $_" }
    Start-Sleep -Seconds 5
    try { Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8091/shutdown' -TimeoutSec 30 | Out-Null } catch { Say "$name : shutdown err: $_" }
    $null = $proc.WaitForExit(600000)
    Say "$name : server exited"
}

RunArm 'p0t0'  0  $false
RunArm 'p0t8'  8  $false
RunArm 'p0t16' 16 $true
RunArm 'p0t24' 24 $false
RunArm 'p1t24' 24 $false
RunArm 'p1t16' 16 $false
RunArm 'p1t8'  8  $false
RunArm 'p1t0'  0  $false

foreach ($f in @('J:\ShadowZero\target\bench\route313.log.bin', 'J:\ShadowZero\target\bench\route313.dump.txt')) {
    if (Test-Path $f) { Say ("trace artifact {0} {1} B" -f $f, (Get-Item $f).Length) } else { Say "trace artifact $f MISSING" }
}

Say 'resuming 8081'
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8081/v1/engine/resume' -TimeoutSec 120 | Out-Null
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Seconds 15
    try { $s = Invoke-RestMethod -Uri 'http://127.0.0.1:8081/v1/status' -TimeoutSec 10; if (-not $s.busy) { Say '8081 idle'; break } } catch {}
}
Say 'wrapperdone'
