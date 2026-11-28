import json, os, pathlib, subprocess, sys, time, urllib.request

PORT = 8091
EXE = "J:/ShadowZero/target-dev/release/shadowzero.exe"
MODEL = "J:/Models/Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18"
DIR = pathlib.Path("J:/ShadowZero/bench/selfctx-2026-11-27")
OUT = DIR / "results_v2.jsonl"
CAP = [
    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
    "J:/ShadowZero/tools/run_capped.ps1", "-CapGiB", "28", "-FloorGiB", "3",
]
ARGS = f"serve {MODEL} --host 127.0.0.1 --port {PORT} --gpus 0,1 --power-limit 5070=200,5060=150 --ctx 16384 --ram-tier-gib 16 --ram-floor-gib 2.5"
RUNS = [
    ("on", "A"), ("off", "A"), ("off", "A"), ("on", "A"),
    ("off", "B"), ("on", "B"), ("on", "B"), ("off", "B"),
]


def listener_pids(port):
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"(Get-NetTCPConnection -State Listen -LocalPort {port} -ErrorAction SilentlyContinue).OwningProcess"],
        capture_output=True, text=True,
    )
    return sorted({int(x) for x in r.stdout.split() if x.strip().isdigit() and int(x) > 0})


def port_alive(port):
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200
    except Exception:
        return False


def stop_bench(proc):
    try:
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/shutdown", data=b"", method="POST"), timeout=30)
    except Exception:
        pass
    try:
        proc.wait(timeout=45)
    except Exception:
        proc.kill()
    t0 = time.time()
    while time.time() - t0 < 60:
        pids = listener_pids(PORT)
        if not pids:
            return
        for pid in pids:
            subprocess.run(["powershell", "-NoProfile", "-Command", f"Stop-Process -Id {pid} -Force -ErrorAction SilentlyContinue"])
        time.sleep(2)


assert not listener_pids(8081), f"8081 is active: {listener_pids(8081)}"
assert not listener_pids(PORT), f"{PORT} is already in use: {listener_pids(PORT)}"

no_mcp = DIR / "no_mcp.json"
no_mcp.write_text('{"mcpServers": {}}', encoding="utf-8")
if OUT.exists():
    OUT.unlink()

env = os.environ.copy()
env["SHADOWZERO_MCP_CONFIG"] = str(no_mcp)

with open(DIR / "srv_v2.out", "w", encoding="utf-8") as fo, open(DIR / "srv_v2.err", "w", encoding="utf-8") as fe:
    proc = subprocess.Popen(CAP + ["-Out", str(DIR / "srv_v2.srv"), "-Exe", EXE, "-Arguments", ARGS],
                            stdout=fo, stderr=fe, env=env)
    try:
        t0 = time.time()
        while time.time() - t0 < 600:
            if proc.poll() is not None:
                err = (DIR / "srv_v2.srv.err").read_text(encoding="utf-8", errors="replace")[-600:] if (DIR / "srv_v2.srv.err").exists() else ""
                raise RuntimeError(f"server exited early rc={proc.returncode}: {err}")
            if port_alive(PORT):
                break
            time.sleep(2)
        else:
            raise TimeoutError("8091 did not become healthy within 600 s")
        print(f"8091 ready in {time.time() - t0:.1f} s", flush=True)

        for idx, (arm, task) in enumerate(RUNS, 1):
            print(f"[{idx}/{len(RUNS)}] running arm={arm} task={task} ...", flush=True)
            r = subprocess.run(["node", str(DIR / "ab_selfctx.js"), arm, task, str(PORT), str(OUT)],
                               capture_output=True, text=True, timeout=2400)
            print(" ", r.stdout.strip(), flush=True)
            if r.returncode != 0:
                print("  STDERR:", r.stderr[-400:], flush=True)
    finally:
        stop_bench(proc)
        print(f"8091 cleanup complete; listeners={listener_pids(PORT)}", flush=True)
