"""Fixed greedy prompts (the first 4 of bench/dfdata/varied36.json, 200 tokens each, no prompt cache) against a server; the replies go to OUT_JSON so two servers'
replies can be compared token for token (the verify-prefetch race check, STATUS 219).

  python race_client.py PORT OUT_JSON"""
import json, sys, time, urllib.request

port, out = int(sys.argv[1]), sys.argv[2]
P = json.load(open(r'J:\ShadowZero\bench\dfdata\varied36.json', encoding='utf-8'))
res = []
for k in range(4):
    body = json.dumps({"messages": [{"role": "user", "content": P[k]}], "max_tokens": 200, "temperature": 0, "cache_prompt": False,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                                                 headers={"Content-Type": "application/json"}), timeout=900))
    t = r.get("timings", {})
    text = r["choices"][0]["message"]["content"]
    res.append(text)
    print(f"race #{k}: {t.get('predicted_n')} tok at {t.get('predicted_per_second', 0):.1f} tok/s, {time.time() - t0:.1f} s | {text[:60]!r}", flush=True)
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False)
