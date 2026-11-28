"""A/B of the no-rebuild DECODE levers (2026-11-22 speed plan, phase 1), port 8092.
The live 8081 engine is PARKED first (POST /v1/engine/park) and resumed at the end.

The live log shows draft chains stopping at ~3 tokens (position stats: pos0 67% right,
pos1 63%, pos2 66%, pos3..7 100% right but tried only 4-12 times each): the DFlash chain
stops after a draft the selector gives less than `--dflash-min-p` (default 0.5; the
SHADOWZERO_SPEC_MIN_P env is the MTP/lookup-chain gate, not this one), and
SHADOWZERO_DYN_NEURAL_K (adaptive depth) is off by default. Arms:

  base     stock (drafter, --spec 3, --dflash-min-p 0.5)
  minp7    --dflash-min-p 0.7          (shallower chains: stop sooner)
  minp3    --dflash-min-p 0.3          (deeper chains: draft further before stopping)
  spec5    --spec 5                     (policy base 5: k adapts 4..6)
  spec7d   --spec 7 + SHADOWZERO_DYN_NEURAL_K=1  (k adapts 6..8 up to MAX_VERIFY 8)

Each arm: a ~60k-char prompt read from nothing, then decoding 300 tokens greedy over the
deep context (tools/kv_ram_client.py, 2 runs). Decode tok/s is what counts; prompt tok/s
is read off the same lines to confirm nothing moved there.  The server runs under
tools/run_capped.ps1 (-CapGiB 28 -FloorGiB 3: tier 16 + 12, the shadowzero-bench rule).

  python tools/spec_decode_ab.py [arms]   e.g. `python tools/spec_decode_ab.py minp3 spec7d`
"""
import json, os, subprocess, sys, time, urllib.error, urllib.request

MODEL = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
PORT = 8092
EXE = "J:/ShadowZero/target-dev/release/shadowzero.exe"
BASE = ["serve", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "--gpus", "0,1", "--power-limit", "5070=200,5060=150", "--ctx", "65536",
        "--ram-tier-gib", "16", "--ram-floor-gib", "2.5"]
# every model load goes through the cap/watchdog wrapper (docs/TOOLS.md:20); the cap
# covers the RAM tier plus the process plus headroom, the way shadowzero-bench sizes it (main.rs:199-204)
CAP = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
       "J:/ShadowZero/tools/run_capped.ps1", "-CapGiB", "28", "-FloorGiB", "3"]

ARMS = {
    "auto":     ([], {}),
    "split15":  (["--split", "15"], {}),
    "split16":  (["--split", "16"], {}),
    "split17":  (["--split", "17"], {}),
    "base":     ([], {}),
    "spec2":    (["--spec", "2"], {}),
    "slots1":   (["--slots", "1"], {}),
    "spec2_s1": (["--spec", "2", "--slots", "1"], {}),
    "minp7":    (["--dflash-min-p", "0.7"], {}),
    "minp3":    (["--dflash-min-p", "0.3"], {}),
    "spec5":    (["--spec", "5"], {}),
    "spec7d":   (["--spec", "7"], {"SHADOWZERO_DYN_NEURAL_K": "1"}),
    "v0172":    ([], {"SHADOWZERO_REPLAY_FAST": "0", "SHADOWZERO_ATTN_FFN_GRAPHS": "0", "SHADOWZERO_CONV_F32": "0"}),
    "v0173":    ([], {}),
    "admit1":   (["--admit-after", "1"], {}),
    "vrank1":   (["--verify-rank", "1"], {}),
    "surv_cost5": ([], {"SHADOWZERO_DF_SURVIVAL": "cost", "SHADOWZERO_DF_SURVIVAL_CAP": "5"}),
    "surv_cost7": ([], {"SHADOWZERO_DF_SURVIVAL": "cost", "SHADOWZERO_DF_SURVIVAL_CAP": "7"}),
    "surv_t35":   ([], {"SHADOWZERO_DF_SURVIVAL": "0.35", "SHADOWZERO_DF_SURVIVAL_CAP": "7"}),
    "surv_off":   ([], {"SHADOWZERO_DF_SURVIVAL": "0"}),
    "samp_old":   ([], {"SHADOWZERO_SPEC_SAMPLE": "0", "SHADOWZERO_AB_TEMP": "1.0"}),
    "samp_new":   ([], {"SHADOWZERO_SPEC_SAMPLE": "1", "SHADOWZERO_AB_TEMP": "1.0"}),
    "greedy_new": ([], {"SHADOWZERO_AB_TEMP": "0"}),
}
OUT = "J:/ShadowZero/target/bench/spec-2026-11-23"


def post(url, data=b"", timeout=300):
    req = urllib.request.Request(url, data=data, method="POST")
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except Exception as e:
        print(f"  !! POST {url}: {e}")
        return None


def gpu_free():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                       capture_output=True, text=True)
    return [int(x.strip().split()[0]) for x in r.stdout.strip().splitlines()]


def free_ram():
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "(Get-Counter '\\Memory\\Available MBytes').CounterSamples[0].CookedValue"],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip()) / 1024
    except Exception:
        return 0.0


def settle_ram(min_free=30.0, timeout=180):
    """Wait until available RAM stops moving (the live engine's pinned tier being handed
    back to the system) AND has climbed to at least `min_free` GiB, so a launch starts
    from the same place every time (mirrors shadowzero-bench settle_ram, main.rs:231-242).
    Parking 8081 releases ~30 GiB of pinned RAM but it climbs for tens of seconds after
    the GPUs are already free - launching before it settles is what killed the base arm."""
    last, t0 = free_ram(), time.time()
    while time.time() - t0 < timeout:
        time.sleep(3)
        now = free_ram()
        if now >= min_free and abs(now - last) < 0.25:
            return now
        last = now
    print(f"  !! RAM settled at {last:.1f} GiB (wanted >= {min_free}); proceeding anyway", flush=True)
    return last


def wait_ready(proc, name, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = ""
            try:
                tail = open(f"{OUT}/{name}.srv.err", encoding="utf-8", errors="replace").read()[-600:]
            except Exception:
                pass
            raise RuntimeError(f"wrapper exited early code {proc.returncode}; see {OUT}/{name}.srv.err: {tail}")
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                return time.time() - t0
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError("server not ready")


def run_client(script, *args):
    r = subprocess.run([sys.executable, f"J:/ShadowZero/tools/{script}", str(PORT), *map(str, args)],
                       capture_output=True, text=True, timeout=1800)
    print(r.stdout, end="")
    if r.returncode != 0:
        print(f"  !! {script} rc={r.returncode}: {r.stderr[-400:]}")
    return r.stdout


def listener_pids(port):
    """The processes listening on `port` (Get-NetTCPConnection), as ints."""
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"(Get-NetTCPConnection -State Listen -LocalPort {port} -ErrorAction SilentlyContinue).OwningProcess"],
                       capture_output=True, text=True)
    return sorted({int(x) for x in r.stdout.split() if x.strip().isdigit() and int(x) > 0})


def stop_bench(proc):
    """Stop the arm's server and make sure it is GONE before anything else runs (STATUS 211/213): ask it to shut down,
    wait for the run_capped wrapper, then stop whatever still listens on the bench port - by that port only, never 8081 -
    because killing the wrapper alone leaves shadowzero.exe running with its RAM tier pinned."""
    post(f"http://127.0.0.1:{PORT}/shutdown", timeout=30)
    try:
        proc.wait(timeout=60)
    except Exception:
        proc.kill()
    t0 = time.time()
    while time.time() - t0 < 90:
        pids = listener_pids(PORT)
        if not pids:
            return True
        for pid in pids:
            print(f"  stopping the server still on {PORT} (pid {pid})", flush=True)
            subprocess.run(["powershell", "-NoProfile", "-Command", f"Stop-Process -Id {pid} -Force -ErrorAction SilentlyContinue"])
        time.sleep(3)
    print(f"  !! something still listens on {PORT} after 90 s: {listener_pids(PORT)}", flush=True)
    return False


def run_arm(name, extra_flags, extra_env):
    os.makedirs(OUT, exist_ok=True)
    env = os.environ.copy()
    env.update(extra_env)
    # no MCP servers for a bench server: they are child processes (python, node) the measurement does not use
    no_mcp = f"{OUT}/no_mcp.json"
    with open(no_mcp, "w") as f:
        f.write('{"mcpServers": {}}')
    env["SHADOWZERO_MCP_CONFIG"] = no_mcp
    args = " ".join(BASE + extra_flags)
    # the wrapper writes the server's stdout to {name}.srv and its stderr to {name}.srv.err
    with open(f"{OUT}/{name}.out", "w") as fo, open(f"{OUT}/{name}.err", "w") as fe:
        proc = subprocess.Popen(CAP + ["-Out", f"{OUT}/{name}.srv", "-Exe", EXE, "-Arguments", args],
                                stdout=fo, stderr=fe, env=env)
        try:
            print(f"[{name}] ready in {wait_ready(proc, name):.0f} s  gpu_used_mib={gpu_free()}  env={extra_env or '-'}  flags={' '.join(extra_flags) or '-'}", flush=True)
            run_client("kv_ram_client.py", 60000, 2, extra_env.get("SHADOWZERO_AB_TEMP", "0"))
            time.sleep(2)
        finally:
            stop_bench(proc)
    with open(f"{OUT}/{name}.srv.err", encoding="utf-8", errors="replace") as f:
        err = f.read()


def live_health():
    """8081's /health as a dict ({"status": "ok" | "loading" | "parked", "error"?}); a 503 still has a body."""
    try:
        return json.load(urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=5))
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read() or b"{}")
        except Exception:
            return {"status": f"http {e.code}"}
    except Exception as e:
        return {"status": f"unreachable ({e})"}


# what 8081 needs free to come back: its RAM tier (about 23 GiB on this PC) plus the process, measured on 2026-11-23 as ~39 GiB in all
LIVE_NEEDS_GIB = 40.0


def resume_live(tries=4):
    """Bring 8081 back, safely (STATUS 211/213): only once the bench server is gone and RAM is back to what the live engine
    needs, then POST /v1/engine/resume and let /health decide.  A resume that fails (not enough RAM yet) leaves the engine
    parked with the reason in /health (STATUS 212), so wait for RAM again and retry; a 504 means the reload is still going."""
    if listener_pids(PORT):
        print(f"  a server still listens on {PORT}: stopping it first", flush=True)
        stop_bench(subprocess.Popen(["cmd", "/c", "exit 0"]))
    for i in range(tries):
        print(f"  RAM before resume try {i + 1}: {settle_ram(min_free=LIVE_NEEDS_GIB, timeout=300):.1f} GiB free", flush=True)
        print(f"  resume try {i + 1}:", post("http://127.0.0.1:8081/v1/engine/resume", timeout=600), flush=True)
        t0 = time.time()
        while time.time() - t0 < 300:
            h = live_health()
            if h.get("status") == "ok":
                print("  live engine back to ok", flush=True)
                return True
            if h.get("status") == "parked":
                print(f"  still parked: {h.get('error', '(no error given)')}", flush=True)
                break
            time.sleep(5)
    print("  !! live engine did not come back to ok within the retries; check 8081 yourself", flush=True)
    return False


if __name__ == "__main__":
    arms = sys.argv[1:] or list(ARMS)
    # 8081 is parked and resumed only when it is running: a closed ShadowZero stays closed
    live = live_health().get("status") in ("ok", "loading", "parked")
    if live:
        print("parking live engine on 8081 ...", flush=True)
        print("  park:", post("http://127.0.0.1:8081/v1/engine/park"), flush=True)
    else:
        print("8081 is not running: nothing to park, and it will not be started at the end", flush=True)
    if listener_pids(PORT):
        print(f"  !! something already listens on {PORT}: {listener_pids(PORT)} - stopping it (bench port only)", flush=True)
        stop_bench(subprocess.Popen(["cmd", "/c", "exit 0"]))
    t0 = time.time()
    while time.time() - t0 < 150:
        if max(gpu_free()) < 2500:
            break
        time.sleep(5)
    else:
        print("  !! the live engine did not release the GPUs within 150 s; arms may fail to load")
    print(f"  RAM settling: {settle_ram():.1f} GiB free", flush=True)
    try:
        for a in arms:
            flags, env = ARMS[a]
            run_arm(a, flags, env)
            print(f"  RAM settling between arms: {settle_ram():.1f} GiB free", flush=True)
    finally:
        stop_bench(subprocess.Popen(["cmd", "/c", "exit 0"])) if listener_pids(PORT) else None
        if live:
            print("resuming live engine on 8081 ...", flush=True)
            resume_live()
        print("done", flush=True)
