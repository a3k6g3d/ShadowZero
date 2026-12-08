# STATUS 290: multi-turn growth client. ONE session, 6 turns on a growing history:
# turn 0 = the 9,538-token document; turns 1-5 each append a 4,000-char excerpt question.
# History grows ~9.5k -> ~17.5k tokens; every turn re-feeds it, so PLE re-reads scale with
# growth. Writes target\bench\pleturn290-{tag}.jsonl (one line per turn).
import json, sys, time, urllib.request, hashlib

port = 8091
tag = "x"
args = sys.argv[1:]
for i in range(0, len(args), 2):
    if args[i] == "--port": port = int(args[i+1])
    if args[i] == "--tag": tag = args[i+1]

text = open(r"J:/ShadowZero/docs/STATUS.md", encoding="utf-8", errors="replace").read()[20000:20000+28000]
# five follow-up questions, each quoting a distinct slice of the same document
qs = [text[a:a+4000] for a in range(0, 20000, 4000)][:5]

msgs = [{"role": "user", "content": text}]
out = open(rf"J:\ShadowZero\target\bench\pleturn290-{tag}.jsonl", "w")
for turn in range(6):
    if turn > 0:
        msgs.append({"role": "user", "content": f"Answer in one short sentence, based on what you already read: which section does this excerpt come from and what is it about? {qs[turn-1]}"})
    body = {"messages": msgs, "max_tokens": 24, "temperature": 0, "stream": False,
            "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    wall = time.time() - t0
    tim = r.get("timings", {})
    txt = r["choices"][0]["message"].get("content") or ""
    msgs.append({"role": "assistant", "content": txt})
    rec = {"turn": turn, "prompt_n": tim.get("prompt_n"), "prompt_ms": tim.get("prompt_ms"),
           "pred_n": tim.get("predicted_n"), "pred_ms": tim.get("predicted_ms"),
           "wall_s": round(wall, 2), "hash": hashlib.sha256(txt.encode()).hexdigest()[:8], "tag": tag}
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(rec)
out.close()
