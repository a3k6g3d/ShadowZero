"""Sampling sweep for Shadow (STATUS 227): which temperature / presence penalty / min-p (then top-p, repeat and frequency penalty, top-k)
keeps the model coherent and concise - little thinking on simple questions, every hard one still right.

Six prompts with automatic checks (no model grading): three simple (a fact, a JSON reformat, a one-sentence summary), three hard (a
logic puzzle with one answer, a mutable-default-argument bug, a strict format constraint).  Each request is what a Shadow chat sends
without tools: the page's default persona as the system prompt, thinking effort "medium" (the page's default: a 4,000-token thinking
budget), max_tokens 6,144 so the engine's budget, not the cap, ends a long think (a cap hit is still recorded).

Stages (results are appended to results.jsonl; a run that stops resumes where it was):
  grid     temperature [0.6, 0.8, 1.0] x presence_penalty [0, 0.5, 1.0] x min_p [0, 0.05], top_k 20, top_p 0.95, seed 42
  extras   the grid's best, varied one setting at a time: top_p 0.8 / 1.0, repeat_penalty 1.05 / 1.1, frequency_penalty 0.3, min_p 0.1, top_k 40
  confirm  the best 3 so far plus the page's two presets (Focused 0.6, Model default 1.0) on seeds 7 and 123
  xhigh    the winner and the user's current preset at effort xhigh (12,000-token budget), seed 42

The bench server runs on 8092 with --slots 2 and two requests at a time (the A/B harness's helpers park 8081 and bring it back).
  python bench/sampling-2026-11-25/sweep.py [run | report]"""
import json, os, re, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product

sys.path.insert(0, "J:/ShadowZero/tools")
import spec_decode_ab as h  # noqa: E402

h.EXE = "J:/ShadowZero/target/release/shadowzero.exe"
h.OUT = OUT = "J:/ShadowZero/target/bench/sampling-2026-11-25"
RESULTS = f"{OUT}/results.jsonl"
URL = f"http://127.0.0.1:{h.PORT}/v1/chat/completions"
MAX_TOKENS = 6144

ui = open("J:/ShadowZero/crates/shadowzero-serve/src/ui.rs", encoding="utf-8").read()
PERSONA = json.loads(re.search(r'const DEFAULT_PERSONA = ("(?:[^"\\]|\\.)*");', ui).group(1))

# ---- the prompts and their checks
PUZZLE = ("Five runners - A, B, C, D and E - finished a race with no ties. Exactly two runners finished between A and C. "
          "E finished immediately before B. C did not finish first. D did not finish last. D finished before A. A finished before B. "
          "What was the finishing order, from first to last? End with the order on its own line, like: X, X, X, X, X")


def puzzle_answers():
    out = []
    for p in permutations("ABCDE"):
        q = {c: i for i, c in enumerate(p)}
        if abs(q["A"] - q["C"]) == 3 and q["B"] == q["E"] + 1 and q["C"] != 0 and q["D"] != 4 and q["D"] < q["A"] and q["A"] < q["B"]:
            out.append("".join(p))
    return out


assert puzzle_answers() == ["DAEBC"], puzzle_answers()

BUG = '''What does this print, why, and how do you fix it?

```python
def add_item(item, basket=[]):
    basket.append(item)
    return basket

a = add_item("apple")
b = add_item("pear")
print(a)
```'''

PARAGRAPH = ("The town of Millbrook opened a new footbridge over the Ash River in March. The bridge cut the walk from the railway "
             "station to the market from twenty minutes to five. Shop owners near the market reported noticeably more customers in the first month.")


def plain(t):
    """The answer without markdown decoration."""
    t = re.sub(r"```[a-z]*\n?|```", "", t)
    return re.sub(r"[*_#>`]", "", t).strip()


def sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+", plain(t).replace("\n", " ").strip()) if s.strip()]


def check_boil(a):
    return bool(re.search(r"\b100\b", a)) and bool(re.search(r"\b212\b", a))


def check_json(a):
    m = re.search(r"\{.*\}", a, re.S)
    try:
        return m is not None and json.loads(m.group(0)) == {"name": "ShadowZero", "language": "Rust", "stars": 42}
    except Exception:
        return False


def check_summary(a):
    s = sentences(a)
    low = a.lower()
    return len(s) == 1 and len(plain(a).split()) <= 40 and "bridge" in low and any(w in low for w in ("customer", "shop", "business", "trade", "sales"))


def check_puzzle(a):
    lines = [re.sub(r"[^A-E]", "", l.upper()) for l in plain(a).splitlines() if re.fullmatch(r"[\sA-E,>\-→.]+", l.strip().upper() or "x")]
    lines = [l for l in lines if len(l) == 5]
    return bool(lines) and lines[-1] == "DAEBC"


def check_bug(a):
    low = a.lower()
    return bool(re.search(r"\[\s*['\"]apple['\"]\s*,\s*['\"]pear['\"]\s*\]", a)) and "none" in low and "default" in low


def check_waves(a):
    s = sentences(a)
    return len(s) == 4 and all(x.startswith("Waves") for x in s) and "," not in plain(a) and len(plain(a).split()) <= 50


PROMPTS = [
    ("s1_fact", "simple", "What is the boiling point of water at sea level, in Celsius and in Fahrenheit?", check_boil),
    ("s2_json", "simple", "Turn this list into a JSON object with the keys name, language and stars (stars as a number). Reply with only the JSON.\n"
     "- name: ShadowZero\n- language: Rust\n- stars: 42", check_json),
    ("s3_summary", "simple", "Summarize this paragraph in one sentence:\n\n" + PARAGRAPH, check_summary),
    ("c1_puzzle", "complex", PUZZLE, check_puzzle),
    ("c2_bug", "complex", BUG, check_bug),
    ("c3_waves", "complex", "Write exactly 4 sentences about the ocean. Every sentence must begin with the word \"Waves\". "
     "Do not use any commas. Use no more than 50 words in total.", check_waves),
]
CHECKS = {p[0]: p[3] for p in PROMPTS}

BASE = {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0, "frequency_penalty": 0.0}
FOCUSED = dict(BASE)
MODEL_DEFAULT = dict(BASE, temperature=1.0)


def key(cfg):
    return json.dumps({k: cfg[k] for k in sorted(BASE)}, sort_keys=True)


def label(cfg):
    names = {"temperature": "t", "top_k": "k", "top_p": "p", "min_p": "minp", "presence_penalty": "pres", "repeat_penalty": "rep", "frequency_penalty": "freq"}
    return " ".join(f"{names[k]}{cfg[k]:g}" for k in ("temperature", "presence_penalty", "min_p", "top_p", "top_k", "repeat_penalty", "frequency_penalty")
                    if k in ("temperature", "presence_penalty", "min_p") or cfg[k] != BASE[k])


# ---- running
lock = threading.Lock()


def done_rows():
    if not os.path.exists(RESULTS):
        return []
    return [json.loads(l) for l in open(RESULTS, encoding="utf-8") if l.strip()]


def one(stage, cfg, seed, effort, pid):
    prompt = next(p for p in PROMPTS if p[0] == pid)
    body = dict(cfg, seed=seed, model="shadow", stream=False, max_tokens=MAX_TOKENS, reasoning_effort=effort, cache_prompt=True,
                messages=[{"role": "system", "content": PERSONA}, {"role": "user", "content": prompt[2]}])
    t0 = time.time()
    try:
        req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"content-type": "application/json"}, method="POST")
        r = json.load(urllib.request.urlopen(req, timeout=900))
        ch = r["choices"][0]
        msg = ch["message"]
        answer, think = msg.get("content") or "", msg.get("reasoning_content") or ""
        if not think and "</think>" in answer:
            think, answer = answer.split("</think>", 1)
            think = think.replace("<think>", "")
        answer = answer.strip()
        toks = r.get("usage", {}).get("completion_tokens", 0)
        share = len(think) / max(1, len(think) + len(answer))
        row = dict(stage=stage, config=key(cfg), label=label(cfg), seed=seed, effort=effort, prompt=pid, category=prompt[1],
                   thinking_chars=len(think), thinking_tokens=round(toks * share), answer_chars=len(answer), answer_words=len(answer.split()),
                   completion_tokens=toks, hit_max_tokens=ch.get("finish_reason") == "length",
                   finish=ch.get("finish_reason"), passed=bool(answer) and CHECKS[pid](answer),
                   tok_s=round(r.get("timings", {}).get("predicted_per_second", 0), 1), wall_s=round(time.time() - t0, 1), answer=answer[:1200])
    except Exception as e:
        row = dict(stage=stage, config=key(cfg), label=label(cfg), seed=seed, effort=effort, prompt=pid, category=prompt[1], error=str(e)[:300],
                   passed=False, hit_max_tokens=False, thinking_tokens=0, answer_chars=0, wall_s=round(time.time() - t0, 1))
    with lock:
        with open(RESULTS, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    mark = "ok  " if row["passed"] else "FAIL"
    print(f"  {mark} {stage:7s} {row['label']:28s} seed {seed:3d} {effort:6s} {pid:10s} think {row.get('thinking_tokens', 0):5d} tok  answer {row.get('answer_words', 0):4d} words  "
          f"{row.get('tok_s', 0):5.1f} tok/s {row['wall_s']:6.1f} s{'  CAP' if row['hit_max_tokens'] else ''}{'  ERROR ' + row['error'] if 'error' in row else ''}", flush=True)
    return row


def run_jobs(stage, jobs):
    have = {(r["stage"], r["config"], r["seed"], r["effort"], r["prompt"]) for r in done_rows() if "error" not in r}
    todo = [j for j in jobs if (stage, key(j[0]), j[1], j[2], j[3]) not in have]
    print(f"[{stage}] {len(jobs)} requests, {len(todo)} to run", flush=True)
    # the hard prompts first in each pair of workers, so the two slots finish together
    todo.sort(key=lambda j: (key(j[0]), j[3][0] != "c"))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda j: one(stage, *j), todo))


# ---- scoring
def table(rows, stage=None):
    """Per config: complex pass rate, simple pass rate, mean thinking tokens on simple / complex prompts, mean answer words on simple, cap hits."""
    by = {}
    for r in rows:
        if stage and r["stage"] not in stage:
            continue
        by.setdefault(r["config"], []).append(r)
    out = []
    for cfg, rs in by.items():
        cx, sp = [r for r in rs if r["category"] == "complex"], [r for r in rs if r["category"] == "simple"]
        mean = lambda xs, k: sum(x.get(k, 0) for x in xs) / max(1, len(xs))
        out.append(dict(config=cfg, label=rs[0]["label"], n=len(rs), complex_pass=sum(r["passed"] for r in cx) / max(1, len(cx)),
                        simple_pass=sum(r["passed"] for r in sp) / max(1, len(sp)), simple_think=mean(sp, "thinking_tokens"),
                        complex_think=mean(cx, "thinking_tokens"), simple_words=mean(sp, "answer_words"), caps=sum(r["hit_max_tokens"] for r in rs),
                        errors=sum("error" in r for r in rs), tok_s=mean([r for r in rs if r.get("tok_s")], "tok_s")))
    # 100% on the hard prompts and no cap hit first, then every simple one right, then the least thinking on simple prompts
    out.sort(key=lambda c: (-(c["complex_pass"] == 1 and c["caps"] == 0 and c["errors"] == 0), -c["complex_pass"], -c["simple_pass"], c["simple_think"]))
    return out


def best_configs(rows, stages, n):
    return [json.loads(c["config"]) for c in table(rows, stages)[:n]]


def markdown(t, top=None):
    lines = ["| # | config | hard pass | simple pass | think tok (simple) | think tok (hard) | answer words (simple) | cap hits | tok/s | runs |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, c in enumerate(t[:top] if top else t, 1):
        lines.append(f"| {i} | {c['label']} | {c['complex_pass']:.0%} | {c['simple_pass']:.0%} | {c['simple_think']:.0f} | {c['complex_think']:.0f} | "
                     f"{c['simple_words']:.0f} | {c['caps']} | {c['tok_s']:.1f} | {c['n']} |")
    return "\n".join(lines)


def report():
    rows = [r for r in done_rows()]
    import csv
    with open(f"{OUT}/sampling_sweep_results.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["stage", "label", "seed", "effort", "prompt", "category", "thinking_chars", "thinking_tokens", "answer_chars", "answer_words",
                "completion_tokens", "hit_max_tokens", "finish", "passed", "tok_s", "wall_s", "error"]
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(f"{OUT}/results.json", "w", encoding="utf-8"), indent=1)
    for title, stages in [("grid (seed 42)", {"grid"}), ("grid + extras (seed 42)", {"grid", "extras"}),
                          ("confirm: seeds 42, 7, 123 together", {"grid", "extras", "confirm"}), ("xhigh effort", {"xhigh"})]:
        t = table(rows, stages)
        if title.startswith("confirm"):
            confirmed = {r["config"] for r in rows if r["stage"] == "confirm"}
            t = [c for c in t if c["config"] in confirmed]
        if t:
            print(f"\n### {title}\n\n{markdown(t, 12)}")
    per = {}
    for r in rows:
        per.setdefault(r["prompt"], []).append(r["passed"])
    print("\n### pass rate by prompt, all runs\n\n" + "\n".join(f"- {p}: {sum(v)}/{len(v)}" for p, v in sorted(per.items())))


def run():
    os.makedirs(OUT, exist_ok=True)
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
    env = os.environ.copy()
    no_mcp = f"{OUT}/no_mcp.json"
    open(no_mcp, "w").write('{"mcpServers": {}}')
    env["SHADOWZERO_MCP_CONFIG"] = no_mcp
    args = " ".join(h.BASE + ["--slots", "2"])
    proc = None
    try:
        with open(f"{OUT}/server.out", "w") as fo, open(f"{OUT}/server.err", "w") as fe:
            proc = subprocess.Popen(h.CAP + ["-Out", f"{OUT}/sweep.srv", "-Exe", h.EXE, "-Arguments", args], stdout=fo, stderr=fe, env=env)
            print(f"[server] ready in {h.wait_ready(proc, 'sweep'):.0f} s", flush=True)
            ids = [p[0] for p in PROMPTS]
            grid = [dict(BASE, temperature=t, presence_penalty=pp, min_p=mp) for t, pp, mp in product([0.6, 0.8, 1.0], [0.0, 0.5, 1.0], [0.0, 0.05])]
            run_jobs("grid", [(c, 42, "medium", p) for c in grid for p in ids])
            best = best_configs(done_rows(), {"grid"}, 1)[0]
            print(f"[extras] around the grid's best: {label(best)}", flush=True)
            extras = [dict(best, top_p=0.8), dict(best, top_p=1.0), dict(best, repeat_penalty=1.05), dict(best, repeat_penalty=1.1),
                      dict(best, frequency_penalty=0.3), dict(best, min_p=0.1), dict(best, top_k=40)]
            run_jobs("extras", [(c, 42, "medium", p) for c in extras for p in ids])
            leaders = best_configs(done_rows(), {"grid", "extras"}, 3)
            confirm = leaders + [c for c in (FOCUSED, MODEL_DEFAULT) if key(c) not in {key(x) for x in leaders}]
            # seed 42 of the presets is in the grid already (they are grid points)
            run_jobs("confirm", [(c, s, "medium", p) for c in confirm for s in (7, 123) for p in ids])
            rows = done_rows()
            ranked = [c for c in table(rows, {"grid", "extras", "confirm"}) if c["config"] in {key(x) for x in confirm}]
            winner = json.loads(ranked[0]["config"])
            print(f"[xhigh] winner {label(winner)} against Model default", flush=True)
            run_jobs("xhigh", [(c, 42, "xhigh", p) for c in ([winner] + ([MODEL_DEFAULT] if key(winner) != key(MODEL_DEFAULT) else [])) for p in ids])
            time.sleep(2)
    finally:
        if proc:
            h.stop_bench(proc)
        if live:
            print("resuming live engine on 8081 ...", flush=True)
            h.resume_live()
        print("done", flush=True)
    report()


if __name__ == "__main__":
    (report if sys.argv[1:] == ["report"] else run)()
