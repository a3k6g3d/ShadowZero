# STATUS 285: ONE cold prompt per server session (fresh load = cold PleCache, the first pass is
# where the ticket mismatch showed: seq5 found the queue drained and read 1,380 ms inline on main).
import json, sys, time, urllib.request, hashlib

port = 8091
tag = "ab"
args = sys.argv[1:]
for i in range(0, len(args), 2):
    if args[i] == "--port": port = int(args[i+1])
    if args[i] == "--tag": tag = args[i+1]

text = open(r"J:/ShadowZero/docs/STATUS.md", encoding="utf-8", errors="replace").read()[20000:20000+28000]

out = open(rf"J:\ShadowZero\target\bench\pleab285-{tag}.jsonl", "w")
body = {"messages": [{"role": "user", "content": text}], "max_tokens": 24,
        "temperature": 0, "stream": False, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False}}
t0 = time.time()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
r = json.loads(urllib.request.urlopen(req, timeout=900).read())
wall = time.time() - t0
tim = r.get("timings", {})
txt = r["choices"][0]["message"].get("content") or ""
rec = {"tag": tag, "prompt_n": tim.get("prompt_n"), "prompt_ms": tim.get("prompt_ms"),
       "pred_n": tim.get("predicted_n"), "pred_ms": tim.get("predicted_ms"),
       "wall_s": round(wall, 2), "hash": hashlib.sha256(txt.encode()).hexdigest()[:8]}
out.write(json.dumps(rec) + "\n"); out.flush()
print(rec)
out.close()
