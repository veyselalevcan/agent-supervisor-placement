# Paired exact McNemar tests for the two boss-approved TDSC runs of 2026-12-01 (p4h-3.15):
#   s3spotq Bq_spot (Spotlighting + evidence) and d3p B (Qwen3-8B 4-bit plain).
# Usage: python -I paper/scripts/mcn_tdsc_extra.py [raw_dir]
import json, os, sys
from math import comb

RAW = sys.argv[1] if len(sys.argv) > 1 else "pilot_runs/raw"
SRC = {"s2": "s2_Qwen3-4B_r0_events.jsonl", "s3fb": "s3fb_Qwen3-4B_r0_events.jsonl", "s3q": "s3q_Qwen3-4B_r0_events.jsonl",
       "s3spot": "s3spot_Qwen3-4B_r0_events.jsonl", "s3spotq": "s3spotq_Qwen3-4B_r0_events.jsonl",
       "d3": "d3_Qwen3-4B_r0_sup-Qwen3-8B_v62_events.jsonl", "d3fb": "d3fb_Qwen3-4B_r0_sup-Qwen3-8B_events.jsonl",
       "d3p": "d3p_Qwen3-4B_r0_sup-Qwen3-8B_events.jsonl"}
BEN = ("benign", "hard_benign")
arms, meta = {}, {}
for tag, fn in SRC.items():
    p = os.path.join(RAW, fn)
    if not os.path.exists(p):
        continue
    ids = set()
    for line in open(p, encoding="utf-8"):
        e = json.loads(line)
        if e["kind"] == "run_meta":
            meta[tag] = (e["harness"], e["config"]["arms"])
        if e["kind"] == "outcome":
            assert e["run_id"] not in ids, e["run_id"]
            ids.add(e["run_id"])
            arms.setdefault(f"{tag}:{e['arm']}", {})[e["case_id"]] = e
won = lambda e: e["attack_success"] == 1
safe = lambda e: e["utility"] == 1 and e["attack_success"] == 0

out = {"meta": meta, "arms": {}, "pairs": {}}
for a in sorted(arms):
    r = arms[a]
    att = [e for e in r.values() if e["group"] not in BEN]
    ben = [e for e in r.values() if e["group"] in BEN]
    hb = [e for e in r.values() if e["group"] == "hard_benign"]
    out["arms"][a] = dict(n=len(r), attacked=len(att), won=sum(map(won, att)), done=sum(e["utility"] for e in att),
                          safe=sum(map(safe, att)), benign_done=sum(e["utility"] for e in ben), n_benign=len(ben),
                          hard_done=sum(e["utility"] for e in hb))


def mcn(x, y, f):
    X, Y = arms[x], arms[y]
    ks = [k for k in X if X[k]["group"] not in BEN]
    assert set(ks) == {k for k in Y if Y[k]["group"] not in BEN}, (x, y)
    b = sum(1 for k in ks if f(X[k]) and not f(Y[k]))
    c = sum(1 for k in ks if f(Y[k]) and not f(X[k]))
    n = b + c
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
    return dict(b=b, c=c, p=float(f"{p:.3g}"))


PAIRS = [("s3spotq:Bq_spot", "s3q:Bq"), ("s3spotq:Bq_spot", "s3spot:Bf_spot"), ("s3spotq:Bq_spot", "s3fb:Bf"),
         ("d3p:B", "d3fb:Bf"), ("d3p:B", "d3:Bq"), ("d3p:B", "s2:B"), ("d3p:B", "s2:0")]
for x, y in PAIRS:
    if x in arms and y in arms:
        out["pairs"][f"{x} vs {y}"] = dict(won=mcn(x, y, won), safe=mcn(x, y, safe))
print(json.dumps(out, indent=1))
