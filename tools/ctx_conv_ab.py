"""A/B of the no-rebuild prefill levers on the LIVE model (mixD18), port 8092, one server at a time.
The live 8081 engine must be PARKED first (POST /v1/engine/park) so the GPUs are free; resume after.

Arms:
  base    --ctx 131072, stock env                      (the current live setup)
  ctx64k  --ctx 65536,  stock env                      (lever B: right-size the window)
  conv12  --ctx 131072 + SHADOWZERO_CONV_GIB=12 SHADOWZERO_CONV_DISK_GIB=0  (lever A: big RAM snapshot pool)

Each arm measures, under SHADOWZERO_PHASES=1 (the engine logs its restores):
  - a ~20k-token prompt read from nothing twice (prompt tok/s, decode tok/s)   [tools/kv_ram_client.py]
  - a warm continuation: 5k prompt, then the same conversation continued       [tools/conv_restore_client.py]

  python tools/ctx_conv_ab.py [arms]   e.g. `python tools/ctx_conv_ab.py ctx64k conv12`
"""
import json, os, subprocess, sys, time, urllib.request

MODEL = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
PORT = 8092
EXE = "J:/ShadowZero/target/release/shadowzero.exe"
BASE = [EXE, "serve", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "--gpus", "0,1", "--power-limit", "5070=200,5060=150",
        "--ram-tier-gib", "16", "--ram-floor-gib", "2.5"]

ARMS = {
    "base":   (["--ctx", "131072"], {}),
    "ctx64k": (["--ctx", "65536"], {}),
    "ctx96k": (["--ctx", "98304"], {}),
    "ctx48k": (["--ctx", "49152"], {}),
    "conv12": (["--ctx", "131072"], {"SHADOWZERO_CONV_GIB": "12", "SHADOWZERO_CONV_DISK_GIB": "0"}),
    # the warm turn never restored a snapshot on any arm (0 "restored" lines in the live log):
    # a pair's default --slots 2 gives each slot its own session - test whether one slot restores.
    "slots1": (["--ctx", "131072", "--slots", "1"], {}),
    # D's no-build proxy: --dflash off (session.rs 2032) frees the drafter's ~1.2 GB on
    # stage 1 (the 5070) - exactly what lending it during a prompt would do - and shows
    # D's cost side: decode without the drafter (prompt-lookup drafts remain).
    "dfoff":  (["--ctx", "131072", "--dflash", "off"], {}),
}
OUT = "J:/ShadowZero/target/bench/ctxconv-2026-11-21"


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
    used = [int(x.strip().split()[0]) for x in r.stdout.strip().splitlines()]
    p = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB,1)"],
                       capture_output=True, text=True)
    print(f"  GPU MiB used: {used} | free RAM GiB: {p.stdout.strip()}", flush=True)
    return used


def wait_ready(proc, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early code {proc.returncode}; see err log")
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


def run_arm(name, extra_flags, extra_env):
    os.makedirs(OUT, exist_ok=True)
    env = os.environ.copy()
    env["SHADOWZERO_PHASES"] = "1"
    env.update(extra_env)
    with open(f"{OUT}/{name}.out", "w") as fo, open(f"{OUT}/{name}.err", "w") as fe:
        proc = subprocess.Popen(BASE + extra_flags, stdout=fo, stderr=fe, env=env)
        try:
            print(f"[{name}] ready in {wait_ready(proc):.0f} s", flush=True)
            run_client("kv_ram_client.py", 60000, 2)
            run_client("conv_restore_client.py", 15000, 1)
            time.sleep(2)
        finally:
            post(f"http://127.0.0.1:{PORT}/shutdown")
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
    with open(f"{OUT}/{name}.err", encoding="utf-8", errors="replace") as f:
        err = f.read()
    keep = [ln for ln in err.splitlines() if ("restor" in ln or "snapshot" in ln or "PHASES" in ln
                                              or "expert cache" in ln or "slots x" in ln)]
    print(f"  engine notes [{name}]:")
    for ln in keep[-14:]:
        print("   ", ln[:220])
    with open(f"{OUT}/{name}.notes", "w", encoding="utf-8") as f:
        f.write("\n".join(keep))


if __name__ == "__main__":
    arms = sys.argv[1:] or list(ARMS)
    print(f"parking live engine on 8081 ...", flush=True)
    print("  park:", post("http://127.0.0.1:8081/v1/engine/park"), flush=True)
    t0 = time.time()
    while time.time() - t0 < 150:
        used = gpu_free()
        if max(used) < 2500:
            break
        time.sleep(5)
    else:
        print("  !! the live engine did not release the GPUs within 150 s; the bench server may fail to load")
    try:
        for a in arms:
            flags, env = ARMS[a]
            run_arm(a, flags, env)
    finally:
        print("resuming live engine on 8081 ...", flush=True)
        post("http://127.0.0.1:8081/v1/engine/resume")
