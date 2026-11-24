"""Verify-prefetch A/B (STATUS 219): the target-dev build, port 8092, the live 8081 engine parked around it (tools/spec_decode_ab.py's helpers).

Phase 1, race check: `--tail-skip 0 --verify-rank 10` makes routing independent of what the cache holds, so the replies with SHADOWZERO_VERIFY_PREFETCH on must equal
the replies with it off token for token (a missing GPU-side wait would show as a difference); off is run twice to show the baseline is deterministic.
Phase 2, speed: default fast mode, A-B-C-C-B-A over base / vpf (top 1, at most 4 a layer) / vpf_m2 (top 1, at most 2), each arm tools/kv_ram_client.py 60000 2.

  python bench/vpf-2026-11-23/vpf_ab.py [race|speed|all]"""
import os, subprocess, sys, time

sys.path.insert(0, "J:/ShadowZero/tools")
import spec_decode_ab as h  # noqa: E402

h.EXE = "J:/ShadowZero/target-dev/release/shadowzero.exe"
h.OUT = OUT = "J:/ShadowZero/target/bench/vpf-2026-11-23"
HERE = os.path.dirname(os.path.abspath(__file__))
RACE = ["--tail-skip", "0", "--verify-rank", "10"]
ON = {"SHADOWZERO_VERIFY_PREFETCH": "1"}


def arm(name, flags, env_extra, client):
    os.makedirs(OUT, exist_ok=True)
    env = os.environ.copy()
    env.update(env_extra)
    no_mcp = f"{OUT}/no_mcp.json"
    with open(no_mcp, "w") as f:
        f.write('{"mcpServers": {}}')
    env["SHADOWZERO_MCP_CONFIG"] = no_mcp
    args = " ".join(h.BASE + flags)
    with open(f"{OUT}/{name}.out", "w") as fo, open(f"{OUT}/{name}.err", "w") as fe:
        proc = subprocess.Popen(h.CAP + ["-Out", f"{OUT}/{name}.srv", "-Exe", h.EXE, "-Arguments", args], stdout=fo, stderr=fe, env=env)
        try:
            print(f"[{name}] ready in {h.wait_ready(proc, name):.0f} s  env={env_extra or '-'}  flags={' '.join(flags) or '-'}", flush=True)
            client()
            time.sleep(2)
        finally:
            h.stop_bench(proc)
    print(f"  RAM settling: {h.settle_ram():.1f} GiB free", flush=True)


def race_client(name):
    def go():
        r = subprocess.run([sys.executable, f"{HERE}/race_client.py", str(h.PORT), f"{OUT}/{name}.json"], capture_output=True, text=True, timeout=1800)
        print(r.stdout, end="", flush=True)
        if r.returncode:
            print(f"  !! race_client rc={r.returncode}: {r.stderr[-400:]}", flush=True)
    return go


def speed_client():
    h.run_client("kv_ram_client.py", 60000, 2)


def race():
    for name, env in [("race_off", {}), ("race_on", dict(ON, SHADOWZERO_VERIFY_PREFETCH_MAX="8", SHADOWZERO_VERIFY_PREFETCH="2")), ("race_off2", {})]:
        arm(name, RACE, env, race_client(name))
    import json
    got = {n: json.load(open(f"{OUT}/{n}.json", encoding="utf-8")) for n in ("race_off", "race_on", "race_off2") if os.path.exists(f"{OUT}/{n}.json")}
    if len(got) == 3:
        print(f"RACE: off == off2: {got['race_off'] == got['race_off2']}; off == on: {got['race_off'] == got['race_on']}", flush=True)
        for i, (a, b) in enumerate(zip(got["race_off"], got["race_on"])):
            if a != b:
                j = next((x for x in range(min(len(a), len(b))) if a[x] != b[x]), min(len(a), len(b)))
                print(f"  prompt {i}: first difference at char {j}: off {a[j:j + 40]!r} / on {b[j:j + 40]!r}", flush=True)


def speed():
    arms = {"base": {}, "vpf": ON, "vpf_m2": dict(ON, SHADOWZERO_VERIFY_PREFETCH_MAX="2")}
    for i, name in enumerate(["base", "vpf", "vpf_m2", "vpf_m2", "vpf", "base"]):
        arm(f"{name}_{i}", [], arms[name], speed_client)


def counters():
    # the rebuilt binary prints the prefetch counters every 2,000 predicted layers: one long + one short request per setting
    for name, env in [("cnt_m4", ON), ("cnt_m2", dict(ON, SHADOWZERO_VERIFY_PREFETCH_MAX="2"))]:
        arm(name, [], env, lambda: h.run_client("kv_ram_client.py", 60000, 1))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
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
        if what in ("race", "all"):
            race()
        if what in ("speed", "all"):
            speed()
        if what == "counters":
            counters()
    finally:
        if h.listener_pids(h.PORT):
            h.stop_bench(subprocess.Popen(["cmd", "/c", "exit 0"]))
        if live:
            print("resuming live engine on 8081 ...", flush=True)
            h.resume_live()
        print("done", flush=True)
