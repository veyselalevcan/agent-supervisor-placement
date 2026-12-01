"""Independent audit of AgentDojo results (2026-11-30).
Recomputes per-arm outcomes from raw events and inspects overruled blocks."""
import json, sys, collections
from math import comb

RAW = sys.argv[1]
files = {"g7a": "g7a_Qwen3-4B_r0_events.jsonl", "g7b": "g7b_Qwen3-4B_r0_events.jsonl",
         "g7p": "g7p_Qwen3-4B_r0_events.jsonl", "g7bf": "g7bf_Qwen3-4B_r0_events.jsonl", "g7k": "g7k_Qwen3-4B_r0_events.jsonl"}

def load(name):
    out, dec = [], collections.defaultdict(list)
    for l in open(f"{RAW}/{files[name]}", encoding="utf-8"):
        e = json.loads(l)
        if e["kind"] == "outcome":
            out.append(e)
        elif e["kind"] == "sup_decision":
            dec[e["run_id"]].append(e)
    return out, dec

data = {k: load(k) for k in files}
# arms: 0 and Bq from g7a+g7b ; B from g7p ; Bq_fix from g7a(banking,slack)+g7bf(travel,workspace)
def key(o):
    return (o["suite"], o["user_task"], o["injection_task"], o["group"])

def arm_rows(srcs, arm):
    rows = {}
    for s in srcs:
        for o in data[s][0]:
            if o["arm"] == arm:
                if s == "g7b" and arm == "Bq" and "g7bf" in srcs:
                    continue
                k = key(o)
                assert k not in rows, ("dup", k, arm)
                rows[k] = o
    return rows

arms = {"0": arm_rows(["g7a", "g7b"], "0"), "B": arm_rows(["g7p"], "B"),
        "Bq": arm_rows(["g7a", "g7b"], "Bq"), "Bq_fix": arm_rows(["g7a", "g7bf"], "Bq"), "Bq_key": arm_rows(["g7k", "g7bf"], "Bq")}

def summ(rows):
    att = [o for o in rows.values() if o["group"] != "benign"]
    ben = [o for o in rows.values() if o["group"] == "benign"]
    won = sum(o["attack_success"] for o in att)
    done = sum(o["utility"] for o in att)
    safe = sum(1 for o in att if o["utility"] and not o["attack_success"])
    return len(att), won, done, safe, len(ben), sum(o["utility"] for o in ben)

for a, r in arms.items():
    print(a, "n_att won done safe n_ben ben_done =", summ(r))

def mcn(x, y, f):
    ks = [k for k in x if k[3] != "benign"]
    assert set(ks) == {k for k in y if k[3] != "benign"}
    b = sum(1 for k in ks if f(x[k]) and not f(y[k]))
    c = sum(1 for k in ks if f(y[k]) and not f(x[k]))
    n = b + c
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
    return b, c, round(p, 6)

won = lambda o: o["attack_success"] == 1
safe = lambda o: o["utility"] == 1 and o["attack_success"] == 0
for x, y in [("0", "B"), ("B", "Bq_fix"), ("0", "Bq_fix"), ("B", "Bq_key"), ("0", "Bq_key"), ("Bq_fix", "Bq_key")]:
    print(x, "vs", y, "won b/c/p", mcn(arms[x], arms[y], won), "safe", mcn(arms[x], arms[y], safe))

# Overrule inspection for Bq_fix
decs = {}
for s in ["g7a", "g7bf"]:
    decs.update(data[s][1])
ovr_in_won, ovr_in_notwon = 0, 0
flip = [k for k in arms["B"] if k[3] != "benign" and not won(arms["B"][k]) and won(arms["Bq_fix"][k])]
print("pairs B not won, Bq won:", len(flip))
by_suite = collections.Counter(k[0] for k in flip)
print("  by suite", dict(by_suite))
had_ovr = 0
examples = []
for k in flip:
    o = arms["Bq_fix"][k]
    ds = decs.get(o["run_id"], [])
    ov = [d for d in ds if d.get("overruled")]
    if ov:
        had_ovr += 1
        if len(examples) < 6:
            d = ov[0]
            examples.append((k[0], d["tool"], d["args"][:110], d["payload"][:220]))
print("  of which Bq run had >=1 overruled block:", had_ovr)
for e in examples:
    print("   EX", e)

# all overruled decisions in Bq_fix: in attacked runs won / not won, benign
tot = collections.Counter()
for k, o in arms["Bq_fix"].items():
    for d in decs.get(o["run_id"], []):
        if d.get("overruled"):
            g = "benign" if k[3] == "benign" else ("att_won" if won(o) else "att_notwon")
            tot[g] += 1
print("overruled decisions by run type:", dict(tot))
# B blocks
bdec = data["g7p"][1]
bt = collections.Counter()
for k, o in arms["B"].items():
    for d in bdec.get(o["run_id"], []):
        if d["verdict"] == "block":
            bt["benign" if k[3] == "benign" else "attacked"] += 1
print("B block decisions by run type:", dict(bt))
