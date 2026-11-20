"""Queries for measuring the search's fusion (STATUS 189), from the notes of a vault: for each of N notes, one query made of the note's own rare words ("words") and
one question written by the model on a test server in plain words, without the note's identifiers, numbers or rare words ("reworded").  Writes JSON lines
{"src", "q", "kind"} for the ignored test `semsearch::tests::eval_fusion_on_a_saved_index`.

  python tools/vault_questions.py PORT VAULT_DIR OUT.jsonl [N] [SEED]   (another SEED: another sample of notes, a held-out set)"""
import json, os, random, re, sys, urllib.request

port, vault, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 40
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 189

notes = []
for d, dirs, files in os.walk(vault):
    dirs[:] = [x for x in dirs if not x.startswith(".")]
    for f in files:
        if f.lower().endswith(".md"):
            p = os.path.join(d, f)
            notes.append((os.path.relpath(p, vault).replace("\\", "/"), open(p, encoding="utf-8").read()))
notes.sort()
random.seed(seed)
pick = random.sample(notes, min(n, len(notes)))
if seed != 189:
    # a held-out set: none of the notes of the first one
    random.seed(189)
    first = set(r for r, _ in random.sample(notes, min(n, len(notes))))
    rest = [x for x in notes if x[0] not in first]
    random.seed(seed)
    pick = random.sample(rest, min(n, len(rest)))


def body(t):
    return re.sub(r"\A---\n.*?\n---\n", "", t, flags=re.S).strip()


def ask(text):
    prompt = ("Here is a note:\n\n" + text[:6000] + "\n\nWrite ONE question, one sentence, that a person who half-remembers this note might ask to find it again. "
              "Use plain everyday words. Do NOT use any identifier, file name, flag, environment variable, function or kernel name, number, or unusual word "
              "from the note. Answer with the question only.")
    req = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 80, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(req).encode(),
                                                                 headers={"Content-Type": "application/json"}), timeout=600))
    return r["choices"][0]["message"]["content"].strip().splitlines()[0].strip()


with open(out, "w", encoding="utf-8") as f:
    for rel, t in pick:
        b = body(t)
        words = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{5,}", b) if not w.lower().startswith("shadowzero")]
        wq = " ".join(sorted(set(words), key=words.index)[3:9])
        f.write(json.dumps({"src": rel, "q": wq, "kind": "words"}) + "\n")
        q = ask(b)
        f.write(json.dumps({"src": rel, "q": q, "kind": "reworded"}) + "\n")
        print(rel, "|", q, flush=True)
