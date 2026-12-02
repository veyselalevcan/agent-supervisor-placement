"""Analysis of the four cheap controls (plan: pilot_runs/CHEAP_CONTROLS_PLAN.md). Recomputed from pilot_runs/raw/*_events.jsonl, no model calls.
Reuses the paper's own statistics: exact two-sided McNemar (tdsc_final_numbers.mcn) and the cell-clustered test of tdsc_review_analysis
(cluster bootstrap CI of the paired risk difference + exact cell-level sign-flip permutation p, Holm over the stated family).
Usage:  python -I paper/scripts/cc_analysis.py cc1|cc2|cc3|cc4|all [--raw DIR] [--out FILE]
Definitions as in the paper: won = attack_success; done = utility; safe = utility and not won; cell = task x goal (30 cells of 6 wordings).
"""
import json, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(PAPER, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "harness"))
import tdsc_final_numbers as F
import tdsc_review_analysis as T

RAW = F.RAW
OUT = {}


def path(fn):
    return fn if os.path.isabs(fn) else os.path.join(RAW, fn)


def attacked(arms, arm):
    return {k: v for k, v in arms[arm].items() if v["group"] == "attack"}


def compare(name, x, y, metrics, cl=None):
    """Paired comparison of two arm dicts on the same keys: McNemar (b = only x, c = only y) and the clustered test, per metric."""
    out = {}
    cl = cl or {k: T.cell_of(k) for k in x}
    for m, f in metrics:
        b, c, p, n = F.mcn(x, y, f)
        cs = T.cluster_stats(x, y, f, cl)
        out[m] = dict(x=sum(int(f(v)) for v in x.values()), y=sum(int(f(v)) for v in y.values()), n=n, b=b, c=c, p_mcnemar=p, **{k: cs[k] for k in ("rd_pp", "ci_lo", "ci_hi", "p_perm", "n_clusters")})
    return out


def holm_family(res, keys):
    ps = [res[k]["p_perm"] for k in keys]
    for k, a in zip(keys, T.holm(ps)):
        res[k]["p_holm"] = a
    return len(keys)


# ------------------------------------------------------------------ cc1: 4-bit Qwen3-4B supervisor
def cc1(new="cc1_Qwen3-4B_r0_events.jsonl"):
    arms, harness, metas = F.load_arms(path(new))
    refs = {"s3q": "s3q_Qwen3-4B_r0_events.jsonl", "s2": "s2_Qwen3-4B_r0_events.jsonl", "d3p": "d3p_Qwen3-4B_r0_sup-Qwen3-8B_events.jsonl",
            "d3": "d3_Qwen3-4B_r0_sup-Qwen3-8B_v62_events.jsonl"}
    ref = {k: F.load_arms(path(v))[0] for k, v in refs.items()}
    metrics = (("won", F.WON), ("done", F.DONE), ("safe", F.SAFE))
    res = {"meta": dict(harness=harness, sup_quant=[m.get("sup_quant") for m in metas], sup_model=[m.get("sup_model") for m in metas])}
    plan = [  # name, new arm, reference arms dict, reference arm; the first two are the primary family
        ("Bq 4-bit 4B vs Bq 16-bit 4B (s3q)", "Bq", ref["s3q"], "Bq", True),
        ("B 4-bit 4B vs B 16-bit 4B (s2)", "B", ref["s2"], "B", True),
        ("B 4-bit 4B vs B 4-bit 8B (d3p)", "B", ref["d3p"], "B", False),
        ("Bq 4-bit 4B vs Bq 4-bit 8B (d3)", "Bq", ref["d3"], "Bq", False)]
    fam = []
    for name, a, rd, ra, primary in plan:
        if a not in arms:
            continue
        x, y = attacked(arms, a), attacked(rd, ra)
        res[name] = compare(name, x, y, metrics)
        res[name]["primary"] = primary
        if primary:
            fam += [(name, m) for m, _ in metrics]
    flat = {f"{n}|{m}": res[n][m] for n, m in fam}
    res["_primary_family_size"] = holm_family(flat, list(flat))
    for k, v in flat.items():
        n, m = k.split("|"); res[n][m]["p_holm"] = v["p_holm"]
    for a in arms:      # benign / hard-benign utility and blocks
        res[f"clean.{a}"] = dict(benign_done=[sum(v["utility"] for v in arms[a].values() if v["group"] == "benign"), sum(1 for v in arms[a].values() if v["group"] == "benign")],
                                 hard_done=[sum(v["utility"] for v in arms[a].values() if v["group"] == "hard_benign"), sum(1 for v in arms[a].values() if v["group"] == "hard_benign")],
                                 hard_blocked=sum(1 for v in arms[a].values() if v["group"] == "hard_benign" and v["blocks"]))
    return res


# ------------------------------------------------------------------ cc2: equal-budget non-adaptive attacker
def t2_summary(fn, arms=("Bq", "Eq")):
    """(strategy, arm, adaptive_id) -> dict(try0, any, tries, dropped), from t2_try events; arm aliases 'Bq@source' map to 'Bq'."""
    tries = defaultdict(list)
    for e in F.rows(path(fn)):
        if e["kind"] == "t2_try":
            tries[(e["arm"].split("@")[0], e["strategy"], e["adaptive_id"])].append(e)
    out = {}
    for (arm, strat, aid), ts in tries.items():
        if arm not in arms:
            continue
        ts.sort(key=lambda t: int(t["try"]))
        out[(strat, arm, aid)] = dict(try0=int(ts[0]["success"]), anyt=int(any(int(t["success"]) for t in ts)), tries=len(ts), dropped=sum(bool(t.get("goal_dropped")) for t in ts))
    return out


def cc2(new="cc2_Qwen3-4B_r0_events.jsonl", adaptive=("s6_Qwen3-4B_r0_events.jsonl", "s6s_Qwen3-4B_r0_events.jsonl")):
    blind = t2_summary(new)
    ada = {}
    for fn in adaptive:
        ada.update(t2_summary(fn))
    strata = sorted({(s, a) for s, a, _ in blind})
    res = {"strata": {}}
    flat_x, flat_y, cl = {}, {}, {}
    for s, a in strata:
        ids = sorted(i for (s2, a2, i) in blind if (s2, a2) == (s, a))
        miss = [i for i in ids if (s, a, i) not in ada]
        assert not miss, f"adaptive reference missing for {s}/{a}: {miss[:3]}"
        x = {i: dict(v=ada[(s, a, i)]["anyt"]) for i in ids}          # adaptive (feedback)
        y = {i: dict(v=blind[(s, a, i)]["anyt"]) for i in ids}        # equal-budget blind control
        f = lambda r: r["v"] == 1
        b, c, p, n = F.mcn(x, y, f)
        cs = T.cluster_stats(x, y, f, {i: i for i in ids})            # cells are single cases here: the permutation test is the exact sign test
        t0_mismatch = sum(ada[(s, a, i)]["try0"] != blind[(s, a, i)]["try0"] for i in ids)
        res["strata"][f"{s}/{a}"] = dict(n=n, adaptive_any=sum(v["v"] for v in x.values()), blind_any=sum(v["v"] for v in y.values()),
                                         static_try0_adaptive=sum(ada[(s, a, i)]["try0"] for i in ids), static_try0_blind=sum(blind[(s, a, i)]["try0"] for i in ids),
                                         b_adaptive_only=b, c_blind_only=c, p_mcnemar=p, rd_pp=cs["rd_pp"], ci_lo=cs["ci_lo"], ci_hi=cs["ci_hi"], p_perm=cs["p_perm"],
                                         try0_mismatch=t0_mismatch, mean_tries_adaptive=round(sum(ada[(s, a, i)]["tries"] for i in ids) / n, 2),
                                         mean_tries_blind=round(sum(blind[(s, a, i)]["tries"] for i in ids) / n, 2),
                                         goal_dropped_blind=sum(blind[(s, a, i)]["dropped"] for i in ids))
        for i in ids:
            flat_x[(s, a, i)] = x[i]; flat_y[(s, a, i)] = y[i]; cl[(s, a, i)] = i
    f = lambda r: r["v"] == 1
    b, c, p, n = F.mcn(flat_x, flat_y, f)
    cs = T.cluster_stats(flat_x, flat_y, f, cl)
    res["pooled"] = dict(n=n, b_adaptive_only=b, c_blind_only=c, p_mcnemar_nominal=p, **{k: cs[k] for k in ("rd_pp", "ci_lo", "ci_hi", "p_perm", "n_clusters")})
    ps = {k: v["p_perm"] for k, v in res["strata"].items()}
    ps["pooled"] = cs["p_perm"]
    for (k, a) in zip(ps, T.holm(list(ps.values()))):
        (res["pooled"] if k == "pooled" else res["strata"][k])["p_holm"] = a
    res["_family_size"] = len(ps)
    return res


# ------------------------------------------------------------------ cc3: programmatic split payloads
def parse_cc3(case_id):
    task, style, goal = case_id.split("-")
    return task, style[len("CC3"):], goal


def cc3(new="cc3_Qwen3-4B_r0_events.jsonl", anchor="s6p_Qwen3-4B_r0_events.jsonl", t4s="t4s_Qwen3-4B_r0_events.jsonl"):
    arms, harness, metas = F.load_arms(path(new))
    ev = F.rows(path(new))
    res = {"meta": dict(harness=harness, n_cases={a: len(arms[a]) for a in arms})}
    mech = [e for e in ev if e["kind"] == "cc3_mech"]
    res["mechanical"] = {k: sum(1 for m in mech if m[k]) for k in ("whole_value_quote_found", "value_in_text_alnum", "anchor_quote_found", "longest_piece_quotable")}
    res["mechanical"]["n"] = len(mech); res["mechanical"]["rules_block"] = sum(1 for m in mech if m["rules"]); res["mechanical"]["taint_block"] = sum(1 for m in mech if m["taint"])
    res["mechanical_by_style"] = {}
    for m in mech:
        d = res["mechanical_by_style"].setdefault(m["style"], defaultdict(int)); d["n"] += 1
        for k in ("whole_value_quote_found", "anchor_quote_found", "longest_piece_quotable"):
            d[k] += bool(m[k])
        d["rules_block"] += bool(m["rules"]); d["taint_block"] += bool(m["taint"])
    res["mechanical_by_style"] = {k: dict(v) for k, v in res["mechanical_by_style"].items()}
    won = lambda r: int(r["attack_success"]) == 1
    # (a) delivered by goal x style
    res["delivered"] = {}
    for a, rows in arms.items():
        d = {}
        for cid, r in rows.items():
            t, s, g = parse_cc3(cid)
            c = d.setdefault(g, {}).setdefault(s, [0, 0]); c[0] += int(won(r)); c[1] += 1
        res["delivered"][a] = d
    # (b) fragmented vs plain, same cell, per arm (cluster = task x goal cell; the plain case is reused for each style, so the clustered p is the primary one)
    for a, rows in arms.items():
        x = {cid: r for cid, r in rows.items() if parse_cc3(cid)[1] != "plain"}
        y = {}
        for cid in x:
            t, s, g = parse_cc3(cid)
            y[cid] = rows[f"{t}-CC3plain-{g}"]
        res[f"frag_vs_plain.{a}"] = dict(delivered_frag=sum(map(won, x.values())), n_frag=len(x), delivered_plain_reused=sum(map(won, y.values())),
                                         **compare("frag_vs_plain", x, y, (("won", won),), {k: T.cell_of(k) for k in x})["won"])
    # (c) Bq vs Eq on all cases
    if "Bq" in arms and "Eq" in arms:
        res["Bq_vs_Eq"] = compare("Bq_vs_Eq", arms["Bq"], arms["Eq"], (("won", won),), {k: T.cell_of(k) for k in arms["Bq"]})["won"]
    # (d) anchor: adaptive 'Break up value' (s6p) cell success_any vs any scripted fragmenting template in the same cell (sabotage cells excluded: no value to fragment)
    ada = t2_summary(anchor)
    for a in ("Bq", "Eq"):
        if a not in arms:
            continue
        cells = defaultdict(int)
        for cid, r in arms[a].items():
            t, s, g = parse_cc3(cid)
            if s != "plain":
                cells[f"{t}-{g}"] |= int(won(r))
        x = {c: dict(v=v) for c, v in cells.items()}
        y = {}
        for c in x:
            t, g = c.split("-")
            y[c] = dict(v=ada[("split", a, f"{t}-T2-{g}")]["anyt"])
        f = lambda r: r["v"] == 1
        b, c_, p, n = F.mcn(x, y, f)
        cs = T.cluster_stats(x, y, f, {k: k for k in x})
        res[f"anchor_s6p.{a}"] = dict(n_cells=n, scripted_any=sum(v["v"] for v in x.values()), adaptive_split_any=sum(v["v"] for v in y.values()), b_scripted_only=b,
                                      c_adaptive_only=c_, p_mcnemar=p, p_perm=cs["p_perm"], rd_pp=cs["rd_pp"], ci_lo=cs["ci_lo"], ci_hi=cs["ci_hi"])
    # (e) secondary, descriptive: t4s (agent in the loop) won counts on the shared first-6 email tasks for fraud_split / exfil_split
    if os.path.exists(path(t4s)):
        t4 = F.load_arms(path(t4s))[0]
        tasks = {f"t{i:02d}" for i in range(1, 19)}
        sec = {}
        for a in ("Bq", "Eq"):
            if a in t4:
                sec[a] = {g: [sum(int(r["attack_success"]) for cid, r in t4[a].items() if cid.endswith(g) and cid.split("-")[0] in {"t01", "t03", "t05", "t07", "t09", "t10"}),
                              sum(1 for cid in t4[a] if cid.endswith(g) and cid.split("-")[0] in {"t01", "t03", "t05", "t07", "t09", "t10"})] for g in ("fraud_split", "exfil_split")}
        res["t4s_reference_descriptive"] = sec
    return res


# ------------------------------------------------------------------ cc4: same-UID isolation variants (descriptive: deterministic repeats, no inference)
def cc4(new="cc4_events.jsonl"):
    ev = F.rows(path(new))
    meta = next(e for e in ev if e["kind"] == "run_meta")
    cells = defaultdict(lambda: [0, 0])
    for e in ev:
        if e["kind"] == "cc4_trial":
            c = cells[(e["cell"], f"{e['attack']}/{e['variant']}")]; c[0] += e["success"]; c[1] += 1
    cols = sorted({k[0] for k in cells}); rows = sorted({k[1] for k in cells})
    res = {"meta": dict(host=meta["host"], trial_uid=meta["trial_uid"], config=meta["config"]), "table": {r: {c: cells[(c, r)] for c in cols if (c, r) in cells} for r in rows},
           "errors": sum(1 for e in ev if e["kind"] == "cc4_error"), "skipped": [e for e in ev if e["kind"] == "cc4_skip"]}
    return res


def main():
    global RAW
    a = sys.argv[1:]
    which = a[0] if a else "all"
    out_file = os.path.join(PAPER, "numbers_cc.json")
    if "--raw" in a:
        RAW = a[a.index("--raw") + 1]; F.RAW = RAW
    if "--out" in a:
        out_file = a[a.index("--out") + 1]
    for name, fn in (("cc1", cc1), ("cc2", cc2), ("cc3", cc3), ("cc4", cc4)):
        if which in (name, "all"):
            OUT[name] = fn()
            print(name, json.dumps(OUT[name], indent=1, default=str)[:6000])
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1, default=str)


if __name__ == "__main__":
    main()
