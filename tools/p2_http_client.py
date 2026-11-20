"""The conversation-slot engine over HTTP (docs/PLAN_PAIR_PIPELINING_2026-11-19.md, P2): the same prompts sent one at a time (twice, to see whether the server is deterministic) and as
two concurrent streams, greedy; prints each phase's wall time and aggregate tokens a second and whether the concurrent replies equal the sequential ones.

    python tools/p2_http_client.py PORT [PROMPTS.json | essay] [N_PROMPTS] [MAX_TOKENS]

`essay`: eight prompts that ask for long answers, so that every reply runs to MAX_TOKENS and two streams stay equally busy (the `varied36` prompts end early, and a stream that is
alone at the tail has nothing to overlap with).
"""
import json
import sys
import threading
import time
import urllib.request

port = int(sys.argv[1])
path = sys.argv[2] if len(sys.argv) > 2 else r"J:\ShadowZero\bench\dfdata\varied36.json"
n = int(sys.argv[3]) if len(sys.argv) > 3 else 8
max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 128
if path == "essay":
    topics = ["the history of the printing press", "how a transistor works", "the causes of the French Revolution", "how vaccines train the immune system",
              "the water cycle and weather", "the rules and strategy of chess", "how compilers turn source code into machine code", "the life cycle of stars"]
    prompts = [f"Write a long, detailed essay with many paragraphs about {t}." for t in topics][:n]
else:
    prompts = json.load(open(path, encoding="utf-8"))[:n]


def ask(text):
    body = json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    return r["choices"][0]["message"]["content"], r.get("usage", {}).get("completion_tokens", 0)


def sequential():
    t0 = time.time()
    out = [ask(p) for p in prompts]
    return out, time.time() - t0


def concurrent(streams=2):
    res = [None] * len(prompts)

    def work(k):
        for i in range(k, len(prompts), streams):
            res[i] = ask(prompts[i])

    t0 = time.time()
    ths = [threading.Thread(target=work, args=(k,)) for k in range(streams)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return res, time.time() - t0


ask(prompts[0])  # warm-up: graphs, caches
phases = [("sequential 1", sequential), ("sequential 2", sequential), ("concurrent 1", concurrent), ("concurrent 2", concurrent), ("sequential 3", sequential)]
base = None
for name, fn in phases:
    out, wall = fn()
    toks = sum(t for _, t in out)
    texts = [x for x, _ in out]
    if base is None:
        base = texts
        same = "(the reference)"
    else:
        same = f"{sum(a == b for a, b in zip(base, texts))} of {len(texts)} replies equal sequential 1"
    print(f"{name}: {toks} tokens in {wall:.2f} s = {toks / wall:.1f} tok/s; {same}", flush=True)
