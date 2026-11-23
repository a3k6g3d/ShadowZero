"""Why do warm follow-ups re-read the whole conversation on the live server? Test cache-hit
variants WITHOUT parking or loading a second server - just requests to 8081 - and read the
engine's own console log for its `restored` / `snapshot` lines.

Variants (each its own fresh conversation, cold turn then a warm continuation of it):
  off/off  thinking off on both turns        (what the probe client does today; re-read on 2026-11-21)
  on/on    thinking on  on both turns        (the reply round-trips WITH its think block)
  off/on   cold off, warm on
  off/off+ empty-think markers prepended to the round-tripped reply (guess at the session's tokens)

  python tools/warm_cache_probe.py [PORT] [CHARS]
"""
import json, os, random, re, sys, time, urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8081
chars = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
LOG = os.path.join(os.environ["APPDATA"], "ShadowZero", "shadowzero-console.log")
text = open("J:/ShadowZero/docs/STATUS.md", encoding="utf-8").read()


def log_pos():
    return os.path.getsize(LOG) if os.path.exists(LOG) else 0


def log_new(pos):
    with open(LOG, encoding="utf-8", errors="replace") as f:
        f.seek(pos)
        return [ln.strip() for ln in f if ("restor" in ln or "snapshot" in ln or "internal error" in ln)]


def ask(messages, thinking, max_tokens=128):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": thinking}}).encode()
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"}), timeout=1200))
    t, u = r.get("timings", {}), r.get("usage", {})
    return r["choices"][0]["message"].get("content") or "", u.get("prompt_tokens", 0), t.get("prompt_ms", 0) / 1000, time.time() - t0


VARIANTS = [("off/off", False, False, False), ("on/on", True, True, False),
            ("off/on", False, True, False), ("off/off+", False, False, True)]

for name, cold_think, warm_think, markers in VARIANTS:
    rid = random.randrange(1 << 30)
    first = f"[{rid}] Here is a long log.\n\n{text[:chars]}\n\nSummarize the main themes in three sentences."
    pos = log_pos()
    reply, pn, pms, wall = ask([{"role": "user", "content": first}], cold_think)
    print(f"{name:9s} cold: {pn} tok in {pms:.2f} s ({pn / max(pms, 1e-6):.0f} tok/s)", flush=True)
    back = reply
    if markers and "<​think>" not in reply:
        back = "<​think>\n​</think>\n" + reply
    msgs = [{"role": "user", "content": first}, {"role": "assistant", "content": back},
            {"role": "user", "content": f"[{rid}] List the three biggest open problems in that log, briefly."}]
    _, pn2, pms2, wall2 = ask(msgs, warm_think, max_tokens=64)
    new = log_new(pos)
    hit = any("restored" in ln for ln in new)
    print(f"{name:9s} warm: {pn2} tok in {pms2:.2f} s ({pn2 / max(pms2, 1e-6):.0f} tok/s eff) "
          f"wall {wall2:.1f} s | restore in engine log: {hit}")
    for ln in new:
        print(f"    log: {ln[:180]}")
    time.sleep(1)
