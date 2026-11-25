"""--split 16 A/B (STATUS 220): does a 16th fully resident layer on the RTX 5060 Ti beat the default 15?

The two-card default (`auto_split_first`, engine.rs) puts layers 0..15 on the 5060 Ti with every expert resident and caps that stage at
15 layers, which leaves ~1.4 GiB of its VRAM unused; `--split 16` moves layer 15 (its ~0.8 GiB of experts, weights and KV) onto it,
which frees the same on the 5070 for its expert cache, but runs that layer on the slower card in a decode chain that is serial.
Arms, A-B-B-A-A-B on the target/release build, port 8092, 8081 parked around it (tools/spec_decode_ab.py's helpers):
  base   the default (auto split, 15)
  s16    --split 16
Each arm: tools/kv_ram_client.py 60000 2 (a ~20k-token prompt read from nothing then 300 tokens, and a short prompt then 300 tokens,
twice), while a thread samples each card's free VRAM every second (the minimum is the headroom actually left).

  python bench/split-2026-11-24/split_ab.py [speed|analyze]"""
import glob, os, re, subprocess, sys, threading, time
from collections import defaultdict

sys.path.insert(0, "J:/ShadowZero/tools")
import spec_decode_ab as h  # noqa: E402

h.EXE = "J:/ShadowZero/target/release/shadowzero.exe"
h.OUT = OUT = "J:/ShadowZero/target/bench/split-2026-11-24"
ARMS = {"base": [], "s16": ["--split", "16"]}
ORDER = ["base", "s16", "s16", "base", "base", "s16"]


def gpu_free_mib():
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    out = {}
    for line in r.stdout.strip().splitlines():
        name, free = line.rsplit(",", 1)
        out[name.strip().replace("NVIDIA GeForce RTX ", "")] = int(free)
    return out


def arm(name, flags):
    os.makedirs(OUT, exist_ok=True)
    env = os.environ.copy()
    no_mcp = f"{OUT}/no_mcp.json"
    with open(no_mcp, "w") as f:
        f.write('{"mcpServers": {}}')
    env["SHADOWZERO_MCP_CONFIG"] = no_mcp
    args = " ".join(h.BASE + flags)
    with open(f"{OUT}/{name}.out", "w") as fo, open(f"{OUT}/{name}.err", "w") as fe:
        proc = subprocess.Popen(h.CAP + ["-Out", f"{OUT}/{name}.srv", "-Exe", h.EXE, "-Arguments", args], stdout=fo, stderr=fe, env=env)
        try:
            ready = h.wait_ready(proc, name)
            split = next((l.strip() for l in open(f"{OUT}/{name}.srv.err", encoding="utf-8", errors="replace") if "two cards:" in l), "?")
            print(f"[{name}] ready in {ready:.0f} s  flags={' '.join(flags) or '-'}\n  {split}\n  VRAM free MiB at ready: {gpu_free_mib()}", flush=True)
            low, stop = {}, threading.Event()

            def sample():
                while not stop.is_set():
                    for k, v in gpu_free_mib().items():
                        low[k] = min(low.get(k, v), v)
                    stop.wait(1.0)
            t = threading.Thread(target=sample, daemon=True)
            t.start()
            h.run_client("kv_ram_client.py", 60000, 2)
            stop.set()
            t.join()
            print(f"  VRAM free MiB, lowest during the requests: {low}", flush=True)
            time.sleep(2)
        finally:
            h.stop_bench(proc)
    print(f"  RAM settling: {h.settle_ram():.1f} GiB free", flush=True)


def speed():
    for i, name in enumerate(ORDER):
        arm(f"{name}_{i}", ARMS[name])


def analyze():
    """Per arm: the client's long / short decode and prompt tok/s from run.log, and the engine's speculation lines summed."""
    cur, rows = None, defaultdict(lambda: defaultdict(list))
    for line in open(f"{OUT}/run.log", encoding="utf-8", errors="replace"):
        m = re.match(r"\[(\w+?)_\d\] ready", line)
        if m:
            cur = m.group(1)
        m = re.match(r"long\s+#\d: prompt (\d+) tok at (\d+) tok/s; decode \d+ tok at ([\d.]+) tok/s", line)
        if m and cur:
            rows[cur]["prompt"].append(float(m.group(2)))
            rows[cur]["long"].append(float(m.group(3)))
        m = re.match(r"short\s+#\d: prompt \d+ tok; decode \d+ tok at ([\d.]+) tok/s", line)
        if m and cur:
            rows[cur]["short"].append(float(m.group(1)))
    for a in ARMS:
        r = rows[a]
        print(f"{a:5s} " + "  ".join(f"{k} {sum(v) / len(v):.1f} ({', '.join(f'{x:g}' for x in v)})" for k, v in r.items() if v))
    pat = re.compile(r"speculation: (\d+) passes .*?, (\d+) of (\d+) drafted tokens accepted, (\d+) tokens in [\d.]+ s\s+\(drafting ([\d.]+) s, checking ([\d.]+) s, rolling back ([\d.]+) s\)")
    agg = defaultdict(lambda: [0] * 7)
    for f in sorted(glob.glob(f"{OUT}/*_[0-9].srv.err")):
        a = re.sub(r"_\d$", "", os.path.basename(f)[:-len(".srv.err")])
        for line in open(f, encoding="utf-8", errors="replace"):
            m = pat.search(line)
            if m and int(m.group(4)) >= 300:
                for i, v in enumerate(m.groups()):
                    agg[a][i] += float(v)
    for a in ARMS:
        p, acc, dr, n, td, tc, tr = agg[a]
        if p:
            print(f"{a:5s} {p:.0f} passes, {n / p:.2f} tok/pass, {acc / max(dr, 1) * 100:.1f}% accepted; drafting {td / p * 1e3:.2f} ms/pass, "
                  f"checking {tc / p * 1e3:.2f} ms/pass; {n / (td + tc + tr):.1f} tok/s of decode time")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "speed"
    if what == "analyze":
        analyze()
        sys.exit()
    live = h.live_health().get("status") in ("ok", "loading", "parked")
    if live:
        print("parking live engine on 8081 ...", flush=True)
        print("  park:", h.post("http://127.0.0.1:8081/v1/engine/park"), flush=True)
    if h.listener_pids(h.PORT):
        h.stop_bench(subprocess.Popen(["cmd", "/c", "exit 0"]))
    t0 = time.time()
    while time.time() - t0 < 150 and max(h.gpu_free()) >= 2500:
        time.sleep(5)
    print(f"  GPUs used MiB: {h.gpu_free()}; RAM settling: {h.settle_ram():.1f} GiB free", flush=True)
    try:
        speed()
    finally:
        if h.listener_pids(h.PORT):
            h.stop_bench(subprocess.Popen(["cmd", "/c", "exit 0"]))
        if live:
            print("resuming live engine on 8081 ...", flush=True)
            h.resume_live()
        print("done", flush=True)
