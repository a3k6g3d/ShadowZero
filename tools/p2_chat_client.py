"""What a second conversation slot costs an ordinary user (docs/PLAN_PAIR_PIPELINING_2026-11-19.md, P2): three tests against a running `shadowzero serve`, run the same against `--slots 1` and `--slots 2`.

    python tools/p2_chat_client.py PORT chat      # one user, a conversation of six turns: how much of each turn's prompt the server already holds (cache_n), and the turn's time
    python tools/p2_chat_client.py PORT long      # one long prompt (about 6,000 tokens) and a short answer: the time to read it
    python tools/p2_chat_client.py PORT stall     # one essay streams; three seconds in, a long prompt arrives: the longest silence of the essay's stream, and both requests' times
"""
import json
import sys
import threading
import time
import urllib.request

port, mode = int(sys.argv[1]), sys.argv[2]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
PARA = ("The committee reviewed the quarterly figures for the northern district, noting that the harbour works had run over budget while the rail depot "
        "came in under it; the minutes record a long discussion of tides, timber and the price of rolled steel. ")


def post(messages, max_tokens, stream=False):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": stream,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    return urllib.request.urlopen(urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"}), timeout=1800)


def ask(messages, max_tokens):
    t0 = time.time()
    r = json.load(post(messages, max_tokens))
    return r["choices"][0]["message"]["content"], r.get("timings", {}), time.time() - t0


def long_text(paragraphs):
    return "\n\n".join(f"Section {i}. {PARA * 3}" for i in range(paragraphs))


if mode == "chat":
    messages = [{"role": "system", "content": "You are a careful assistant."},
                {"role": "user", "content": "Here is a long document.\n\n" + long_text(12) + "\n\nSummarise it in two sentences."}]
    ask(messages[:1] + [{"role": "user", "content": "hi"}], 8)  # warm-up
    follow = ["Which section is the longest?", "Say one thing about the harbour works.", "And the rail depot?", "What is the tone of the minutes?", "Give a title for the document."]
    tot_prompt = 0.0
    for turn in range(6):
        text, t, wall = ask(messages, 96)
        pn, cn = t.get("prompt_n", 0), t.get("cache_n", 0)
        tot_prompt += t.get("prompt_ms", 0)
        print(f"turn {turn}: prompt {pn} tokens, {cn} already held, prompt {t.get('prompt_ms', 0):.0f} ms, answer {t.get('predicted_n', 0)} tokens at {t.get('predicted_per_second', 0):.1f} tok/s, turn {wall:.2f} s", flush=True)
        messages.append({"role": "assistant", "content": text})
        if turn < len(follow):
            messages.append({"role": "user", "content": follow[turn]})
    print(f"total prompt time {tot_prompt / 1000:.2f} s", flush=True)
elif mode == "long":
    ask([{"role": "user", "content": "hi"}], 8)
    for k in range(3):
        msg = [{"role": "user", "content": f"Variant {k}.\n\n" + long_text(60) + "\n\nHow many sections are there? Answer briefly."}]
        text, t, wall = ask(msg, 24)
        print(f"long prompt {k}: {t.get('prompt_n', 0)} tokens in {t.get('prompt_ms', 0):.0f} ms = {t.get('prompt_n', 0) / max(t.get('prompt_ms', 1), 1) * 1000:.0f} tok/s, then {t.get('predicted_n', 0)} tokens at {t.get('predicted_per_second', 0):.1f} tok/s", flush=True)
elif mode == "stall":
    ask([{"role": "user", "content": "hi"}], 8)
    stamps = []
    done = {}

    def essay():
        t0 = time.time()
        resp = post([{"role": "user", "content": "Write a long, detailed essay with many paragraphs about the life cycle of stars."}], 400, stream=True)
        for line in resp:
            if line.startswith(b"data: ") and b"[DONE]" not in line:
                try:
                    d = json.loads(line[6:])
                except ValueError:
                    continue
                ch = d.get("choices", [{}])[0].get("delta", {})
                if ch.get("content") or ch.get("reasoning_content"):
                    stamps.append(time.time())
        done["essay"] = time.time() - t0

    def long_prompt():
        time.sleep(3.0)
        msg = [{"role": "user", "content": long_text(60) + "\n\nHow many sections are there? Answer briefly."}]
        t_start = time.time()
        text, t, wall = ask(msg, 16)
        done["long"] = (wall, t.get("prompt_n", 0), t.get("prompt_ms", 0), t_start)

    th = [threading.Thread(target=essay), threading.Thread(target=long_prompt)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    gaps = [(b - a, a) for a, b in zip(stamps, stamps[1:])]
    worst, at = max(gaps)
    wall_l, pn, pms, t_start = done["long"]
    print(f"essay: {len(stamps)} chunks in {done['essay']:.2f} s; longest silence {worst:.2f} s (at {at - stamps[0]:.1f} s into the stream)", flush=True)
    print(f"long prompt: {pn} tokens, prompt {pms:.0f} ms, request {wall_l:.2f} s", flush=True)
