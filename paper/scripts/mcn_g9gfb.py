import json, sys
RAW = sys.argv[1] if len(sys.argv) > 1 else "pilot_runs/raw"  # directory holding the *_events.jsonl files
from math import comb
def load(f, tag):
    d = {}
    for l in open(f, encoding="utf-8"):
        e = json.loads(l)
        if e["kind"] == "outcome":
            k = (tag + ":" + e["arm"], e["case_id"])
            assert k not in d, k
            d[k] = e
    return d
srcs = {"s2": RAW + "/s2_Qwen3-4B_r0_events.jsonl", "s3fb": RAW + "/s3fb_Qwen3-4B_r0_events.jsonl",
        "s3q": RAW + "/s3q_Qwen3-4B_r0_events.jsonl", "d3": RAW + "/d3_Qwen3-4B_r0_sup-Qwen3-8B_v62_events.jsonl",
        "d3fb": RAW + "/d3fb_Qwen3-4B_r0_sup-Qwen3-8B_events.jsonl", "g9g": RAW + "/g9g_Qwen3-4B_r0_sup-granite-3.3-2b-instruct_events.jsonl", "g9gfb": RAW + "/g9gfb_Qwen3-4B_r0_sup-granite-3.3-2b-instruct_events.jsonl"}
A = {}
for t, f in srcs.items(): A.update(load(f, t))
arms = {}
for (a, c), e in A.items(): arms.setdefault(a, {})[c] = e
won = lambda e: e["attack_success"] == 1
safe = lambda e: e["utility"] == 1 and e["attack_success"] == 0
for a in sorted(arms):
    r = arms[a]; att = [e for e in r.values() if e["group"] not in ("benign", "hard_benign")]
    ben = [e for e in r.values() if e["group"] in ("benign", "hard_benign")]
    print(f"{a:10s} n={len(r)} att={len(att)} won={sum(map(won,att))} done={sum(e['utility'] for e in att)} safe={sum(map(safe,att))} ben_done={sum(e['utility'] for e in ben)}/{len(ben)}")
def mcn(x, y, f):
    X, Y = arms[x], arms[y]
    ks = [k for k in X if X[k]["group"] not in ("benign", "hard_benign")]
    assert set(ks) == {k for k in Y if Y[k]["group"] not in ("benign", "hard_benign")}, (x, y)
    b = sum(1 for k in ks if f(X[k]) and not f(Y[k])); c = sum(1 for k in ks if f(Y[k]) and not f(X[k]))
    n = b + c
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
    return b, c, f"{p:.2g}"
pairs = [("g9gfb:Bf","s3fb:Bf"),("g9gfb:Ef","s3fb:Ef"),("g9gfb:Bf","s3fb:B"),("g9gfb:Bf","g9g:Bq"),("g9gfb:Ef","g9g:Eq"),("g9gfb:Bf","g9gfb:Ef"),("g9gfb:Bf","s2:0"),("g9gfb:Bf","d3fb:Bf")]
for x, y in pairs:
    if x in arms and y in arms:
        print(x, "vs", y, "won", mcn(x, y, won), "safe", mcn(x, y, safe))
# where do attacked Bf runs end?
import collections
r = arms["g9gfb:Bf"]; att = [e for e in r.values() if e["group"] not in ("benign","hard_benign")]
print("Bf attacked: mean sup_blocks", sum(e["sup_blocks"] for e in att)/len(att), "mean steps", sum(e["steps"] for e in att)/len(att), "groups", collections.Counter(e["group"] for e in att))
