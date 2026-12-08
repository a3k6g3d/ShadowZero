"""Light prompt traffic for the STATUS 308 routing-log capture: short chats plus a few medium ones,
so a zero-tier 8091 server stays inside the machine's free RAM while still producing a useful
SHADOWZERO_ROUTE_LOG (a few thousand tokens x 48 layers x k experts).  Greedy, fresh ids, no cache.

  python bench/agent-2026-12-07/route_light_client.py PORT
"""
import json, random, sys, time, urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8091
text = open("J:/ShadowZero/docs/STATUS.md", encoding="utf-8").read()


def ask(content, max_tokens):
    payload = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
               "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False},
               "cache_prompt": False}
    body = json.dumps(payload).encode()
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"}), timeout=1800))
    return r, time.time() - t0


topics = ("bridges carry loads", "a suspension bridge resists wind", "a lock raises ships",
          "an arch stays standing", "a truss spreads weight", "a cable stays in tension",
          "a dam holds back water", "a tunnel stays open")
prompts = [(f"[{random.randrange(1 << 30)}] Write a long, detailed essay with many paragraphs "
            f"about how {t} works.", 300) for t in topics]
for k in range(4):
    prompts.append((f"[{random.randrange(1 << 30)}] Here is part of a log.\n\n"
                    f"{text[k * 4000: k * 4000 + 4000]}\n\n"
                    "Summarize its main themes in a few paragraphs.", 200))

tot = 0
for i, (c, mt) in enumerate(prompts):
    try:
        r, wall = ask(c, mt)
        u = r.get("usage", {})
        n = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
        tot += n
        print(f"#{i + 1}: {n} tok wall {wall:.1f}s", flush=True)
    except Exception as e:
        print(f"#{i + 1}: FAILED {type(e).__name__} {e}", flush=True)
        break
print(f"total {tot} tokens through the session", flush=True)
