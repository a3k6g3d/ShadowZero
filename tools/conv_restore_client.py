"""Warm-continuation speed for the conversation snapshot pool (lever A, SHADOWZERO_CONV_GIB):
a long prompt read from nothing, then the SAME conversation continued - the follow-up
starts with the stored snapshot's tokens, so the engine restores it and reads only the
reply + the new question instead of the whole history (the 16.3 s -> 0.8 s fix, STATUS 2026-11-03).
Compare two servers: a follow-up restored from the RAM pool is ~1 s, from disk a few s,
re-read at 128k prompt speed ~20 tok/s x 15k = many seconds.

  python tools/conv_restore_client.py PORT [CHARS] [RUNS]
"""
import json, random, sys, time, urllib.request

port = int(sys.argv[1])
chars = int(sys.argv[2]) if len(sys.argv) > 2 else 15000
runs = int(sys.argv[3]) if len(sys.argv) > 3 else 1
text = open("J:/ShadowZero/docs/STATUS.md", encoding="utf-8").read()


def ask(messages, max_tokens=64, fresh=False):
    # a real chat sends its system prompt as message 0 on EVERY turn: conversation_key
    # (engine.rs 759) hashes the first two messages, so without it a follow-up would
    # hash differently from the cold turn and be routed to another slot (a test artifact).
    messages = [{"role": "system", "content": "You are a careful assistant answering about a log."}] + list(messages)
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if fresh:
        body["cache_prompt"] = False
    body = json.dumps(body).encode()
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"}), timeout=3600))
    return r, time.time() - t0


for k in range(runs):
    rid = random.randrange(1 << 30)
    doc = text[k * 1000:k * 1000 + chars]
    first = f"[{rid}] Here is a long log.\n\n{doc}\n\nSummarize the main themes of the log in three sentences."
    r, wall = ask([{"role": "user", "content": first}])
    t, u = r.get("timings", {}), r.get("usage", {})
    reply = r["choices"][0]["message"].get("content") or ""
    print(f"cold  #{k + 1}: prompt {u.get('prompt_tokens')} tok at {t.get('prompt_per_second', 0):.0f} tok/s "
          f"({t.get('prompt_ms', 0) / 1000:.1f} s); wall {wall:.1f} s", flush=True)
    msgs = [{"role": "user", "content": first}, {"role": "assistant", "content": reply},
            {"role": "user", "content": f"[{rid}] Now list the three biggest open problems in that log, briefly."}]
    r, wall = ask(msgs)
    t, u = r.get("timings", {}), r.get("usage", {})
    pn = u.get("prompt_tokens", 0)
    pms = t.get("prompt_ms", 0) / 1000.0
    print(f"warm  #{k + 1}: prompt {pn} tok in {pms:.2f} s ({pn / max(pms, 1e-6):.0f} tok/s eff); "
          f"wall {wall:.1f} s | a full re-read at the cold speed would take "
          f"{pn / max(t.get('prompt_per_second', 1100), 1):.0f} s", flush=True)
