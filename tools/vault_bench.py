"""The vault's tools over HTTP (/v1/tools/execute) on a test server: write N notes (the entries of docs/STATUS.md), then time search (keywords at once, meaning once
the vectors are in), read (with the backlink scan) and the list; and check that a query made of an entry's own words finds that entry first."""
import json, re, statistics, subprocess, sys, threading, time, urllib.request

port = int(sys.argv[1])
n_notes = int(sys.argv[2]) if len(sys.argv) > 2 else 300


def call(name, args, project_id=None):
    body = json.dumps({"name": name, "arguments": args, "project_id": project_id}).encode()
    t0 = time.perf_counter()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/tools/execute", data=body, headers={"Content-Type": "application/json"}), timeout=600))
    return (time.perf_counter() - t0) * 1000, r


def ms(xs):
    xs = sorted(xs)
    return f"median {statistics.median(xs):.1f} ms, p90 {xs[int(len(xs) * 0.9) - 1]:.1f} ms, max {xs[-1]:.1f} ms (n={len(xs)})"


status = open(r"J:\ShadowZero\docs\STATUS.md", encoding="utf-8").read()
entries = [e.strip() for e in re.split(r"\n(?=- \*\*20\d\d-\d\d-\d\d)", status) if e.strip().startswith("- **20")]
entries = entries[-n_notes:]
print(f"{len(entries)} STATUS entries as notes, {sum(len(e) for e in entries) / len(entries):.0f} chars on average", flush=True)

# the most embedder processes alive at once, sampled every half second for the whole run
peak = [0]


def sample():
    while True:
        o = subprocess.run(["tasklist", "/FI", "IMAGENAME eq llama-embedding.exe", "/NH"], capture_output=True, text=True).stdout
        peak[0] = max(peak[0], o.count("llama-embedding.exe"))
        time.sleep(0.5)


threading.Thread(target=sample, daemon=True).start()

# 1. writes (each one also puts the note in the index)
wt = []
names = []
for i, e in enumerate(entries):
    m = re.match(r"- \*\*(\d{4}-\d\d-\d\d) \((\d+)\)", e)
    name = f"status {m.group(2) if m else i}"
    folder = "bench" if i % 2 else "bench2"
    t, r = call("note_write", {"path": f"{folder}/{name}", "text": e[:95000] + (f"\n\nSee also [[status {int(m.group(2)) - 1}]]" if m else "")})
    assert not r["is_error"], r
    wt.append(t)
    # the path the note got (outside a project a path goes in General/), from "Created note <path> (..."
    rel = re.match(r"\w+(?: to)? note (.+?\.md) \(", r["output"]).group(1)
    names.append((rel[:-3], e))
print("write:", ms(wt), flush=True)

# 2. search at once (keywords; the meaning part fills in behind)
queries = []
for rel, e in names[:: max(1, len(names) // 25)]:
    words = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{5,}", e) if not w.lower().startswith("shadowzero")]
    q = " ".join(sorted(set(words), key=words.index)[3:9])
    queries.append((rel, q))


def run_queries(label):
    st, top1 = [], 0
    last = ""
    for rel, q in queries:
        t, r = call("note_search", {"query": q, "max_results": 5})
        st.append(t)
        first = r["output"].split("\n", 1)[0]
        top1 += first.startswith(f"1. {rel}.md:")
        last = r["output"].splitlines()[-1]
    print(f"search {label}: {ms(st)}; the entry first for {top1} of {len(queries)} queries; last line: {last}", flush=True)


run_queries("right after the writes")

# 3. wait for the vectors (the answer's last note says how many chunks have one)
t0 = time.time()
while time.time() - t0 < 1800:
    _, r = call("note_search", {"query": "pair pipelining slots", "max_results": 1})
    # "(meaning search covers X of Y chunks ...)" or, under 90%, "(keyword results: ... X of Y so far)"
    m = re.search(r"meaning search covers (\d+) of (\d+)|(\d+) of (\d+) so far\)", r["output"])
    if not m and "keyword results only" not in r["output"]:
        print(f"vectors for every chunk after {time.time() - t0:.0f} s", flush=True)
        break
    if "keyword results only" in r["output"]:
        print("no embedder:", r["output"].splitlines()[-1], flush=True)
        break
    time.sleep(10)
run_queries("with the vectors")

# 4. reads (each scans the vault for backlinks) and lists
rt = [call("note_read", {"path": rel.rsplit("/", 1)[1]})[0] for rel, _ in names[:: max(1, len(names) // 20)]]
print("read by bare name (+ backlinks):", ms(rt), flush=True)
_, r = call("note_read", {"path": names[len(names) // 2][0].rsplit("/", 1)[1]})
print("  a read ends with:", r["output"].splitlines()[-1][:160], flush=True)
lt = [call("note_read", {"path": "bench"})[0] for _ in range(5)]
print("list a folder:", ms(lt), flush=True)
_, r = call("note_read", {})
print("list with no project:", r["output"].splitlines()[0], flush=True)
print("most embedder processes at once:", peak[0], flush=True)
