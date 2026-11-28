"""ShadowZero bits-per-char (Shannon-style) quality gate runner.

Runs `shadowzero ppl` cleanly under `tools/run_capped.ps1`, saves a baseline
reference metrics JSON, and checks candidate configs/env overrides against a
maximum allowed relative bits-per-char increase (`--max-bpc-delta-pct`).

Example:
  python tools/shannon_gate.py --model I:/models/mixD18 --corpus @data/probe.txt ^
    --baseline "exact:--exact" --arm "bias05:SHADOWZERO_ROUTER_BIAS=0.5"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time


def parse_arm(spec: str) -> tuple[str, dict[str, str], str]:
    """Parse `name:K=V,K2=V2|--flag1 --flag2` -> `(name, env_dict, cli_flags)`."""
    if ":" not in spec:
        return spec, {}, ""
    name, rest = spec.split(":", 1)
    env: dict[str, str] = {}
    flags: list[str] = []
    for part in rest.split(","):
        p = part.strip()
        if not p:
            continue
        if "=" in p and not p.startswith("--"):
            k, v = p.split("=", 1)
            env[k.strip()] = v.strip()
        else:
            flags.append(p)
    return name.strip(), env, " ".join(flags)


def run_ppl_arm(
    exe: str,
    model: str,
    corpus: str,
    common_args: str,
    arm_flags: str,
    arm_env: dict[str, str],
    out_prefix: str,
    extra_ppl_args: list[str],
    cap_gib: int,
    floor_gib: float,
    use_capped: bool,
) -> tuple[int, dict, float]:
    env = os.environ.copy()
    env.update(arm_env)

    arg_list = ["ppl", model, corpus, "--json"]
    if common_args.strip():
        arg_list.extend(shlex.split(common_args, posix=False))
    if arm_flags.strip():
        arg_list.extend(shlex.split(arm_flags, posix=False))
    arg_list.extend(extra_ppl_args)

    t0 = time.time()
    out_txt = f"{out_prefix}.out"
    if use_capped and os.path.exists("tools/run_capped.ps1"):
        arg_str = subprocess.list2cmdline(arg_list)
        cmd = [
            "powershell",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            "tools/run_capped.ps1",
            "-CapGiB",
            str(cap_gib),
            "-FloorGiB",
            str(floor_gib),
            "-Out",
            out_txt,
            "-Exe",
            exe,
            "-Arguments",
            arg_str,
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        rc = proc.returncode
        for line in proc.stdout.splitlines():
            s = line.strip()
            if s:
                print(s, flush=True)
            m = re.match(r"^exit\s+(\d+),", s)
            if m and int(m.group(1)) != 0:
                rc = int(m.group(1))
        stdout_text = open(out_txt, "r", encoding="utf-8", errors="replace").read() if os.path.exists(out_txt) else ""
    else:
        proc = subprocess.run([exe, *arg_list], env=env, capture_output=True, text=True, check=False)
        rc = proc.returncode
        stdout_text = proc.stdout
    elapsed = time.time() - t0

    metrics: dict = {}
    for line in stdout_text.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            metrics = json.loads(s)
            break
    return rc, metrics, elapsed


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ShadowZero bits/char quality gate across candidate configs")
    ap.add_argument("--exe", default="target/release/shadowzero.exe")
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True, help="Text or @path passed to `shadowzero ppl`")
    ap.add_argument("--common", default="", help="Common `shadowzero ppl` args (e.g. '--gpus 0,1 --ram-tier-gib 16 --batch 16 --max-tokens 1024')")
    ap.add_argument("--baseline", default="baseline:", help="Baseline arm spec `name:K=V,--flag`")
    ap.add_argument("--arm", action="append", default=[], help="Candidate arm spec `name:K=V,--flag` (repeatable)")
    ap.add_argument("--max-bpc-delta-pct", type=float, default=0.5)
    ap.add_argument("--cap-gib", type=int, default=28)
    ap.add_argument("--floor-gib", type=float, default=3.5)
    ap.add_argument("--no-capped", action="store_true")
    ap.add_argument("--save-ref", default="", help="Optional path to keep baseline ref JSON")
    args = ap.parse_args()

    if not os.path.exists(args.exe):
        print(f"shannon_gate: executable not found: {args.exe}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="sz_shannon_") as tmp:
        ref_path = args.save_ref or os.path.join(tmp, "baseline_ref.json")
        b_name, b_env, b_flags = parse_arm(args.baseline)
        rc, bm, b_sec = run_ppl_arm(
            args.exe,
            args.model,
            args.corpus,
            args.common,
            b_flags,
            b_env,
            os.path.join(tmp, "baseline"),
            ["--save-ref", ref_path],
            args.cap_gib,
            args.floor_gib,
            not args.no_capped,
        )
        if rc != 0 or not bm:
            print(f"shannon_gate: baseline {b_name!r} failed (rc={rc})", file=sys.stderr)
            return 1

        rows = [
            (
                b_name,
                bm.get("ppl", 0.0),
                bm.get("bpc", 0.0),
                0.0,
                100.0 * bm.get("top1_acc", 0.0),
                b_sec,
                "REF",
            )
        ]

        all_pass = True
        for i, raw_arm in enumerate(args.arm):
            a_name, a_env, a_flags = parse_arm(raw_arm)
            rc, am, a_sec = run_ppl_arm(
                args.exe,
                args.model,
                args.corpus,
                args.common,
                a_flags,
                a_env,
                os.path.join(tmp, f"arm_{i}"),
                ["--check-ref", ref_path, "--max-bpc-delta-pct", str(args.max_bpc_delta_pct)],
                args.cap_gib,
                args.floor_gib,
                not args.no_capped,
            )
            base_bpc = float(bm.get("bpc", 0.0))
            arm_bpc = float(am.get("bpc", 0.0)) if am else 0.0
            delta_pct = 100.0 * (arm_bpc - base_bpc) / base_bpc if (am and base_bpc > 0.0) else float("nan")
            gate = "PASS" if (rc == 0 and am and math.isfinite(delta_pct) and delta_pct <= args.max_bpc_delta_pct) else "FAIL"
            if gate != "PASS":
                all_pass = False
            rows.append(
                (
                    a_name,
                    float(am.get("ppl", 0.0)) if am else 0.0,
                    arm_bpc,
                    delta_pct,
                    100.0 * float(am.get("top1_acc", 0.0)) if am else 0.0,
                    a_sec,
                    gate,
                )
            )

        print("\n| Arm | PPL | BPC | BPC Delta % | Top-1 % | Wall (s) | Gate |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for name, ppl_v, bpc_v, dp, top1, sec, gate in rows:
            dp_str = f"{dp:+.3f}%" if dp == dp else "n/a"
            print(f"| {name} | {ppl_v:.4f} | {bpc_v:.5f} | {dp_str} | {top1:.2f}% | {sec:.1f} | {gate} |")
        return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
