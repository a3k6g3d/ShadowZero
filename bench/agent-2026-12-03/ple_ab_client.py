"""Client for ple_ab282.ps1: 3 long prompts + a 200-token decode on the server at -port.
Writes one JSON line per prompt (prompt_n, prompt_s, decode tps, reply hash) to -Out."""
import argparse, hashlib, json, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8091)
ap.add_argument("--Out", default=r"J:\ShadowZero\target\bench\pleab282-client.jsonl")
a = ap.parse_args()

text = open("J:/ShadowZero/docs/STATUS.md", encoding="utf-8").read()
NL = chr(10)
PROMPTS = [
    ("p1", text[20000:20000 + 28000]),
    ("p2", text[27000:27000 + 28000]),
    ("p3", text[34000:34000 + 28000]),
]
DEC = ("Write a concise technical explanation of how speculative decoding with a verify pass "
       "and rollback works in a transformer + recurrent hybrid model.")


def chat(content, max_tok):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tok,
            "temperature": 0, "stream": False, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    resp = json.load(urllib.request.urlopen(req, timeout=900))
    wall = time.time() - t0
    tim = resp.get("timings", {})
    reply = resp["choices"][0]["message"].get("content") or ""
    return {"prompt_n": tim.get("prompt_n", 0), "prompt_s": tim.get("prompt_ms", 0.0) / 1000.0,
            "pred_n": tim.get("predicted_n", 0), "pred_s": tim.get("predicted_ms", 0.0) / 1000.0,
            "wall_s": wall, "hash": hashlib.sha256(reply.encode("utf-8")).hexdigest()[:8]}


with open(a.Out, "a", encoding="ascii") as f:
    for tag, content in PROMPTS:
        r = chat(content, 24)
        r["tag"] = tag
        f.write(json.dumps(r) + NL)
        print(f"{tag}: {r['prompt_n']} tok in {r['prompt_s']:.2f} s | {r['hash']}", flush=True)
    r = chat(DEC, 200)
    r["tag"] = "decode200"
    f.write(json.dumps(r) + NL)
    print(f"decode200: {r['pred_n']} tok in {r['pred_s']:.2f} s | {r['hash']}", flush=True)
