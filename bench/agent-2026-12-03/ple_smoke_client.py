"""Quick single-prompt client for the smoke test: one STATUS.md slice, 8 tokens."""
import json, time, urllib.request, hashlib
text = open("J:/ShadowZero/docs/STATUS.md", encoding="utf-8").read()
body = {"messages": [{"role": "user", "content": text[20000:20000 + 28000]}],
        "max_tokens": 8, "temperature": 0, "stream": False, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions",
                             json.dumps(body).encode(), {"Content-Type": "application/json"})
t0 = time.time()
resp = json.load(urllib.request.urlopen(req, timeout=900))
tim = resp.get("timings", {})
print(f"prompt {tim.get('prompt_n')} tok in {tim.get('prompt_ms', 0)/1000.0:.2f} s | "
      f"wall {time.time()-t0:.1f} s | hash {hashlib.sha256((resp['choices'][0]['message'].get('content') or '').encode()).hexdigest()[:8]}",
      flush=True)
