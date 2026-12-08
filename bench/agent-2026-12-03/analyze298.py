import json, statistics as st

def load(tag):
    return [json.loads(l) for l in open(f"target/bench/pleturn290-298{tag}.jsonl")]

arms = {"ON0": "ON", "ON3": "ON", "X1": "X", "X2": "X"}
per_turn = {}
for tag in arms:
    for r in load(tag):
        per_turn.setdefault(r["turn"], []).append((tag, r["prompt_ms"], r["pred_ms"], r["hash"]))

for t in sorted(per_turn):
    rows = per_turn[t]
    on = [v[1] for v in rows if arms[v[0]] == "ON"]
    x = [v[1] for v in rows if arms[v[0]] == "X"]
    onv, xv = st.mean(on), st.mean(x)
    detail = " ".join(f"{v[0]}={v[1]:.1f}/{v[3]}" for v in sorted(rows))
    print(f"turn{t}: meanON {onv:9.1f} meanX {xv:9.1f} {(onv-xv)/xv*100:+6.1f}% | {detail}")

onp = [v[2] for t in per_turn for v in per_turn[t] if arms[v[0]] == "ON"]
xp = [v[2] for t in per_turn for v in per_turn[t] if arms[v[0]] == "X"]
print(f"pred_ms mean ON {st.mean(onp):.1f} vs X {st.mean(xp):.1f} = {(st.mean(onp)-st.mean(xp))/st.mean(xp)*100:+.1f}%")

# X2 vs ON only (clean arms: both servers had 32 GiB RAM tier; X1 had 20, confounded)
t0on = st.mean([v[1] for v in per_turn[0] if arms[v[0]] == "ON"])
t0x2 = [v[1] for v in per_turn[0] if v[0] == "X2"][0]
rest_on = st.mean([v[1] for t in per_turn if t > 0 for v in per_turn[t] if arms[v[0]] == "ON"])
rest_x2 = st.mean([v[1] for t in per_turn if t > 0 for v in per_turn[t] if v[0] == "X2"])
print(f"turn0 ON vs X2: {t0on:.1f} vs {t0x2:.1f} = {(t0on-t0x2)/t0x2*100:+.1f}%")
print(f"turns1-5 ON vs X2: {rest_on:.1f} vs {rest_x2:.1f} = {(rest_on-rest_x2)/rest_x2*100:+.1f}%")

for tag in ("298S1", "298S2"):
    r = json.loads(open(f"target/bench/pleab285-{tag}.jsonl").read())
    print(tag, "prompt_ms", r["prompt_ms"], "pred_ms", r["pred_ms"], "hash", r["hash"])
