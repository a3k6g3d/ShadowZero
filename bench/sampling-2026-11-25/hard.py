"""Round 2 of the sampling sweep (STATUS 227): the round-1 grid passed every prompt at effort medium with 32-65 thinking tokens on the simple
ones, so it could not tell the settings apart.  This round uses the effort the user chats at (xhigh, a 12,000-token thinking budget), seven
prompts known to make reasoning models overthink, plus round 1's puzzle and format task, on three seeds:

  t0.6 (the page's Focused preset), t1.0 (Model default, the user's current setting), round 1's leader t1 pres1 minp0.05, t0.6 minp0.05

Same checks style: no model grading; the code answer is run against tests in a separate Python with a timeout.
  python bench/sampling-2026-11-25/hard.py [run | report]"""
import importlib.util, json, os, re, subprocess, sys, tempfile, time

spec = importlib.util.spec_from_file_location("sweep", os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep.py"))
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)
h = sw.h
sw.MAX_TOKENS = 14336   # the xhigh budget (12,000) and an answer after it


def last_day(a):
    days = re.findall(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b", a)
    return days[-1] if days else ""


def check_decimal(a):
    p = sw.plain(a)
    return "9.9" in p and not re.search(r"9\.11\s+is\s+(the\s+)?(larger|bigger|greater)", p, re.I)


def check_strawberry(a):
    return bool(re.search(r"\b(3|three)\b", sw.plain(a), re.I)) and not re.search(r"\b(appears|occurs)\s+(2|two)\b", a, re.I)


def check_ball(a):
    return bool(re.search(r"\$?0?\.05\b|\b5\s*cents|\bfive cents", a, re.I)) and not re.search(r"ball costs?\s*\$?0?\.10\b", a, re.I)


def check_pens(a):
    return bool(re.search(r"\$\s?18\b|\b18(\.00)?\s*(dollars|\$)", a))


def check_days(a):
    return last_day(a) == "Friday"


def check_palindrome(a):
    m = re.findall(r"```(?:python)?\n(.*?)```", a, re.S)
    code = m[-1] if m else a
    if "def is_palindrome" not in code:
        return False
    test = code + """

assert is_palindrome("A man, a plan, a canal: Panama")
assert is_palindrome("No 'x' in Nixon")
assert not is_palindrome("hello")
assert is_palindrome("")
assert is_palindrome("Was it a car or a cat I saw?")
assert not is_palindrome("ab")
print("PASS")
"""
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.py")
        open(f, "w", encoding="utf-8").write(test)
        try:
            r = subprocess.run([sys.executable, "-I", f], capture_output=True, text=True, timeout=10, cwd=d)
            return r.stdout.strip().endswith("PASS")
        except subprocess.TimeoutExpired:
            return False


def check_hash(a):
    s = sw.sentences(a)
    return len(s) <= 2 and len(sw.plain(a).split()) <= 60 and "key" in a.lower()


HARD = [
    ("h1_decimal", "simple", "Which is larger: 9.11 or 9.9?", check_decimal),
    ("h2_letters", "simple", "How many times does the letter r appear in the word strawberry?", check_strawberry),
    ("h3_ball", "simple", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?", check_ball),
    ("h4_pens", "simple", "A shop sells pens at 3 for $2. How much do 27 pens cost?", check_pens),
    ("h5_days", "simple", "Today is Wednesday. What day of the week will it be 100 days from today?", check_days),
    ("h6_hash", "simple", "In at most two sentences, explain what a hash table is.", check_hash),
    ("h7_code", "complex", "Write a Python function is_palindrome(s) that returns True when s reads the same forwards and backwards, "
     "ignoring case and any character that is not a letter or a digit. Reply with only the code in one code block.", check_palindrome),
]
round1 = {p[0]: p for p in sw.PROMPTS}
sw.PROMPTS = HARD + [round1["c1_puzzle"], round1["c3_waves"]]
sw.CHECKS = {p[0]: p[3] for p in sw.PROMPTS}

CONFIGS = [sw.FOCUSED, sw.MODEL_DEFAULT, dict(sw.BASE, temperature=1.0, presence_penalty=1.0, min_p=0.05), dict(sw.BASE, min_p=0.05)]
SEEDS = (42, 7, 123)


def selftest():
    cases = [("h1_decimal", "9.9 is larger than 9.11.", True), ("h1_decimal", "9.11 is larger, since 11 > 9 (vs 9.9).", False),
             ("h2_letters", "The letter r appears 3 times.", True), ("h2_letters", "It appears 2 times.", False),
             ("h3_ball", "The ball costs $0.05.", True), ("h3_ball", "The ball costs $0.10.", False),
             ("h4_pens", "27 pens cost **$18**.", True), ("h4_pens", "$54", False),
             ("h5_days", "100 = 14*7 + 2, so Wednesday + 2 = **Friday**.", True), ("h5_days", "It will be Thursday.", False),
             ("h6_hash", "A hash table stores key-value pairs. It finds a value fast by hashing its key.", True),
             ("h6_hash", "A hash table maps keys. It hashes. It is fast.", False),
             ("h7_code", "```python\ndef is_palindrome(s):\n    t = [c.lower() for c in s if c.isalnum()]\n    return t == t[::-1]\n```", True),
             ("h7_code", "```python\ndef is_palindrome(s):\n    return s == s[::-1]\n```", False)]
    bad = [(p, t) for p, t, want in cases if sw.CHECKS[p](t) != want]
    assert not bad, bad


def run():
    selftest()
    os.makedirs(sw.OUT, exist_ok=True)
    if h.listener_pids(h.PORT):
        h.stop_bench(subprocess.Popen(["cmd", "/c", "exit 0"]))
    live = h.live_health().get("status") in ("ok", "loading", "parked")
    if live:
        print("  park:", h.post("http://127.0.0.1:8081/v1/engine/park"), flush=True)
    print(f"  RAM settling: {h.settle_ram():.1f} GiB free", flush=True)
    env = os.environ.copy()
    env["SHADOWZERO_MCP_CONFIG"] = f"{sw.OUT}/no_mcp.json"
    proc = None
    try:
        with open(f"{sw.OUT}/server2.out", "w") as fo, open(f"{sw.OUT}/server2.err", "w") as fe:
            proc = subprocess.Popen(h.CAP + ["-Out", f"{sw.OUT}/hard.srv", "-Exe", h.EXE, "-Arguments", " ".join(h.BASE + ["--slots", "2"])],
                                    stdout=fo, stderr=fe, env=env)
            print(f"[server] ready in {h.wait_ready(proc, 'hard'):.0f} s", flush=True)
            ids = [p[0] for p in sw.PROMPTS]
            # seed by seed, so a stopped run still has every config on the seeds it finished
            for s in SEEDS:
                sw.run_jobs("hard", [(c, s, "xhigh", p) for c in CONFIGS for p in ids])
            time.sleep(2)
    finally:
        if proc:
            h.stop_bench(proc)
        if live:
            h.resume_live()
        print("done", flush=True)
    report()


def report():
    rows = [r for r in sw.done_rows() if r["stage"] == "hard"]
    t = sw.table(rows)
    print("\n### round 2: xhigh effort, 9 prompts x 3 seeds\n\n" + sw.markdown(t))
    print("\n### per prompt: thinking tokens (mean over seeds) / passes\n")
    labels = [c["label"] for c in t]
    print("| prompt | " + " | ".join(labels) + " |\n|---|" + "---|" * len(labels))
    for pid in [p[0] for p in sw.PROMPTS]:
        cells = []
        for c in t:
            rs = [r for r in rows if r["prompt"] == pid and r["config"] == c["config"]]
            cells.append(f"{sum(r.get('thinking_tokens', 0) for r in rs) / max(1, len(rs)):.0f} / {sum(r['passed'] for r in rs)}of{len(rs)}")
        print(f"| {pid} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    {"report": report, "selftest": selftest}.get(sys.argv[1] if len(sys.argv) > 1 else "run", run)()
