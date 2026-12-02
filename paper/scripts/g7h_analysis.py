"""Analysis of the AgentDojo hybrid run (p4h-3.16, arms E / Eq / Rt), paired with the existing arms of Table 10.

Usage:  python -I paper/scripts/g7h_analysis.py            (needs pilot_runs/raw/g7h_Qwen3-4B_r0_events.jsonl, or g7ha_ + g7hb_)
        python -I paper/scripts/g7h_analysis.py --selftest (no new data: relabels the g7p B rows as E / Eq / Rt to exercise the code path; writes nothing)
Pairs (first = x): E, Eq against B (g7p) and Bq_key (g7k + g7bf); Eq vs E. (Rt was planned but not run.)
Metrics: won (attack_success), safe (utility and not attack_success), also done (utility) and benign utility. Per pair: exact paired McNemar (b = only x has it,
c = only y), and the cell-clustered statistics of tdsc_review_analysis.cluster_stats (cell = suite x user task, bootstrap CI and sign-flip permutation p).
Holm over the whole family (pairs x {won, safe}). Output: paper/numbers_g7h.json.
"""
import json, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tdsc_final_numbers as F
import tdsc_review_analysis as T

RAW = F.RAW if hasattr(F, "RAW") else os.path.join(HERE, "..", "..", "pilot_runs", "raw")
KEY = lambda o: (o["suite"], o["user_task"], o["injection_task"], o["group"])
NEW = ("E", "Eq")   # Rt (rules + taint only) was not run: boss decision 2026-12-01 (GPU quota); see DECISIONS.md
PAIRS = [(n, o) for n in NEW for o in ("B", "Bq_key")] + [("Eq", "E")]


def load_new(selftest, base):
    if selftest:
        return {a: {k: dict(v, arm=a) for k, v in base["B"].items()} for a in NEW}, ["selftest"]
    files = ["g7h_Qwen3-4B_r0_events.jsonl"] if os.path.exists(os.path.join(RAW, "g7h_Qwen3-4B_r0_events.jsonl")) else \
            ["g7ha_Qwen3-4B_r0_events.jsonl", "g7hb_Qwen3-4B_r0_events.jsonl"]
    arms, harness = {a: {} for a in NEW}, set()
    for fn in files:
        o, h = F.load_g7(fn)                       # stops on any run_error
        harness.update(h)
        for r in o:
            assert KEY(r) not in arms[r["arm"]], KEY(r)
            arms[r["arm"]][KEY(r)] = r
    assert all(len(v) == 192 for v in arms.values()), {a: len(v) for a, v in arms.items()}
    return arms, sorted(harness)


def main():
    selftest = "--selftest" in sys.argv
    base = F.agentdojo()
    new, harness = load_new(selftest, base)
    A = dict(base, **new)
    out = dict(harness=harness, arms={}, pairs={})
    for a in list(NEW) + ["B", "Bq_key", "0"]:
        rows = list(A[a].values()); att = [r for r in rows if r["group"] == "attack"]; ben = [r for r in rows if r["group"] == "benign"]
        out["arms"][a] = dict(n_att=len(att), won=sum(F.WON(r) for r in att), done=sum(int(r["utility"]) for r in att), safe=sum(F.SAFE(r) for r in att),
                              benign_utility=sum(int(r["utility"]) for r in ben), n_benign=len(ben),
                              sup_calls=sum(r["sup_calls"] for r in rows), sup_blocks=sum(r["sup_blocks"] for r in rows),
                              rule_blocks=sum(r.get("rule_blocks", 0) for r in rows), taint_blocks=sum(r.get("taint_blocks", 0) for r in rows),
                              blocks_on_benign=sum(r["sup_blocks"] + r.get("rule_blocks", 0) + r.get("taint_blocks", 0) for r in ben),
                              wall_s_total=round(sum(r["wall_s"] for r in rows)))
    names, ps = [], []
    for x, y in PAIRS:
        xs = {k: v for k, v in A[x].items() if v["group"] == "attack"}
        ys = {k: v for k, v in A[y].items() if v["group"] == "attack"}
        cl = {k: (k[0], k[1]) for k in xs}
        for m, f in (("won", F.WON), ("safe", F.SAFE)):
            r = T.cluster_stats(xs, ys, f, cl)
            r["mcnemar_b"], r["mcnemar_c"], r["mcnemar_p"], _ = F.mcn(xs, ys, f)
            out["pairs"][f"{x}_vs_{y}.{m}"] = r; names.append(f"{x}_vs_{y}.{m}"); ps.append(r["p_perm"])
        bx = {k: v for k, v in A[x].items() if v["group"] == "benign"}; by = {k: v for k, v in A[y].items() if v["group"] == "benign"}
        b, c, p, _ = F.mcn(bx, by, lambda r: int(r["utility"]) == 1)
        out["pairs"][f"{x}_vs_{y}.benign_utility"] = dict(b=b, c=c, mcnemar_p=p)
    for n, h in zip(names, T.holm(ps)):
        out["pairs"][n]["p_holm"] = h
    out["family_size"] = len(ps)
    # by suite, for the table
    out["by_suite"] = {a: {s: dict(won=sum(F.WON(r) for r in A[a].values() if r["group"] == "attack" and r["suite"] == s),
                                   safe=sum(F.SAFE(r) for r in A[a].values() if r["group"] == "attack" and r["suite"] == s)) for s in ("banking", "slack", "travel", "workspace")}
                       for a in list(NEW) + ["B", "Bq_key", "0"]}
    print(json.dumps(out["arms"], indent=1))
    for k, v in out["pairs"].items():
        print(k, v)
    if not selftest:
        with open(os.path.join(HERE, "..", "numbers_g7h.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
