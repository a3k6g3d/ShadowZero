import json, glob
for f in sorted(glob.glob(r"target/bench/pleturn290-299*.jsonl")):
    for line in open(f):
        d = json.loads(line)
        if d.get("turn") == 3:
            print(f.split("\\")[-1], "pred_n", d.get("pred_n"), "hash", d.get("hash"))
