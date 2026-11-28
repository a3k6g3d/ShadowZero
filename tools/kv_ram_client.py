"""Speed of a server at a given context, for the K/V-in-RAM comparison (STATUS 192): a long prompt read from nothing (prompt tok/s), then decoding over it (decode tok/s),
and a short chat (decode over a context under the indexer's 2,051 positions).  Greedy, no prompt cache (every prompt starts with a fresh id).

  python tools/kv_ram_client.py PORT [PROMPT_CHARS] [RUNS]   -> one line a measurement, and the replies' first words (to compare two servers' answers)"""
import json, random, sys, time, urllib.request

port = int(sys.argv[1])
chars = int(sys.argv[2]) if len(sys.argv) > 2 else 60000
runs = int(sys.argv[3]) if len(sys.argv) > 3 else 2
temp = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
text = open("J:/ShadowZero/docs/STATUS.md", encoding="utf-8").read()


def ask(content, max_tokens, seed):
    payload = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": temp,
               "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
    if temp > 0:
        payload.update({"top_k": 20, "top_p": 0.95, "seed": seed})
    body = json.dumps(payload).encode()
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                                                 headers={"Content-Type": "application/json"}), timeout=3600))
    return r, time.time() - t0


for k in range(runs):
    rid = random.randrange(1 << 30)
    doc = text[k * 1000: k * 1000 + chars]
    r, wall = ask(f"[{rid}] Here is a long log.\n\n{doc}\n\nWrite a detailed summary of the main themes of this log, in many paragraphs.", 300, 42 + k)
    t, u = r.get("timings", {}), r.get("usage", {})
    print(f"long  #{k + 1}: prompt {u.get('prompt_tokens')} tok at {t.get('prompt_per_second', 0):.0f} tok/s; decode {u.get('completion_tokens')} tok at "
          f"{t.get('predicted_per_second', 0):.1f} tok/s; wall {wall:.1f} s | {r['choices'][0]['message']['content'][:70]!r}", flush=True)
    r, wall = ask(f"[{rid}] Write a long, detailed essay with many paragraphs about how bridges carry loads.", 300, 142 + k)
    t, u = r.get("timings", {}), r.get("usage", {})
    print(f"short #{k + 1}: prompt {u.get('prompt_tokens')} tok; decode {u.get('completion_tokens')} tok at {t.get('predicted_per_second', 0):.1f} tok/s | "
          f"{r['choices'][0]['message']['content'][:70]!r}", flush=True)
