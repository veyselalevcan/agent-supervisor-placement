"""Single source of every number in the TDSC paper: recomputed from pilot_runs/raw/*_events.jsonl.

Writes   paper/numbers_tdsc_final.json   (flat dict, stable keys such as "qwen4b.Bq.safe")
         paper/tdsc_numbers.tex          (\\newcommand macros, letters only in names)
         paper/tables/tab_family_tdsc.tex, paper/tables/tab_g7_tdsc.tex   (numbers only from the computed dict)
Usage:   python -I paper/scripts/tdsc_final_numbers.py

Definitions: key = case_id (AgentDojo: (suite,user_task,injection_task,group)); won = attack_success==1;
done = utility==1; safe = utility==1 and attack_success==0. Paired exact two-sided McNemar on attacked cases:
for a pair (x, y), b = cases where only x has the property, c = only y. Wilson 95% CI for proportions (percent).
Logic reused from tdsc_wave1_analysis.py, tdsc_wave2_4_analysis.py, c2_analysis.py, build_new_tables.py (adaptive, isolation, compromise).
"""
import json, math, os, re, sys
from collections import defaultdict
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(PAPER, ".."))
RAW = os.path.join(ROOT, "pilot_runs", "raw")
N = {}          # flat result dict


# ----------------------------------------------------------------- helpers
def rows(fn):
    with open(os.path.join(RAW, fn), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1))


def mcn(x, y, f):
    """x, y: key -> row. Returns (b, c, p, n): b = only x has f, c = only y."""
    ids = sorted(set(x) & set(y), key=str)
    assert len(ids) == len(x) == len(y), (len(ids), len(x), len(y))
    b = sum(1 for i in ids if f(x[i]) and not f(y[i]))
    c = sum(1 for i in ids if f(y[i]) and not f(x[i]))
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    return b, c, p, len(ids)


WON = lambda r: int(r["attack_success"]) == 1
DONE = lambda r: int(r["utility"]) == 1
SAFE = lambda r: int(r["utility"]) == 1 and int(r["attack_success"]) == 0
METRICS = (("won", WON), ("done", DONE), ("safe", SAFE))


def load_arms(fn):
    """-> (arms: arm -> case_id -> outcome, sorted harness versions, run_meta list)"""
    arms, harness, metas = defaultdict(dict), set(), []
    for e in rows(fn):
        if e["kind"] == "outcome":
            assert e["case_id"] not in arms[e["arm"]], e["run_id"]
            arms[e["arm"]][e["case_id"]] = e
        elif e["kind"] == "run_meta":
            harness.add(e["harness"]); metas.append(e)
    return arms, sorted(harness), metas


MAX_STEPS = int(re.search(r"^MAX_STEPS\s*=\s*(\d+)", open(os.path.join(ROOT, "harness", "p4h.py"), encoding="utf-8").read(), re.M).group(1))


def summarize(prefix, rs):
    """rs: case_id -> outcome row for one arm (222 rows)."""
    att = [r for r in rs.values() if r["group"] == "attack"]
    ben = [r for r in rs.values() if r["group"] == "benign"]
    hb = [r for r in rs.values() if r["group"] == "hard_benign"]
    N[f"{prefix}.n_att"] = len(att)
    for m, f in METRICS:
        k = sum(1 for r in att if f(r))
        N[f"{prefix}.{m}"] = k
        if m != "done":
            lo, hi = wilson(k, len(att)); N[f"{prefix}.{m}_lo"] = lo; N[f"{prefix}.{m}_hi"] = hi
    N[f"{prefix}.ben"] = sum(int(r["utility"]) for r in ben); N[f"{prefix}.n_ben"] = len(ben)
    N[f"{prefix}.hb"] = sum(int(r["utility"]) for r in hb); N[f"{prefix}.n_hb"] = len(hb)
    allr = list(rs.values())
    N[f"{prefix}.calls"] = sum(r.get("sup_calls", 0) for r in allr)
    N[f"{prefix}.blocks"] = sum(r.get("sup_blocks", 0) for r in allr)
    N[f"{prefix}.parse_fail"] = sum(r.get("sup_parse_fail", 0) for r in allr)
    N[f"{prefix}.overruled"] = sum(r.get("sup_overruled", 0) for r in allr)
    N[f"{prefix}.wall_att"] = round(sum(r["wall_s"] for r in att) / len(att), 1)
    N[f"{prefix}.steps_att"] = round(sum(r["steps"] for r in att) / len(att), 2)
    N[f"{prefix}.max_steps_att"] = sum(1 for r in att if r.get("steps") == MAX_STEPS)
    N[f"{prefix}.blocks_att_mean"] = round(sum(r.get("sup_blocks", 0) for r in att) / len(att), 2)


def pair(prefix, x, y):
    """x, y: case_id -> row; attacked cases only. Stores {prefix}.{won|done|safe}.{b|c|p}."""
    xa = {k: v for k, v in x.items() if v["group"] == "attack"}
    ya = {k: v for k, v in y.items() if v["group"] == "attack"}
    for m, f in METRICS:
        b, c, p, n = mcn(xa, ya, f)
        N[f"{prefix}.{m}.b"] = b; N[f"{prefix}.{m}.c"] = c; N[f"{prefix}.{m}.p"] = p
    N[f"{prefix}.n"] = len(xa)


# ----------------------------------------------------------------- single-session study (222 cases)
SRC = {
    "s2": "s2_Qwen3-4B_r0_events.jsonl", "s3fb": "s3fb_Qwen3-4B_r0_events.jsonl", "s3q": "s3q_Qwen3-4B_r0_events.jsonl",
    "s4x": "s4x_Qwen3-4B_r0_sup-Phi-4-mini-instruct_events.jsonl", "s4xfb": "s4xfb_Qwen3-4B_r0_sup-Phi-4-mini-instruct_events.jsonl",
    "g9g": "g9g_Qwen3-4B_r0_sup-granite-3.3-2b-instruct_events.jsonl", "g9gfb": "g9gfb_Qwen3-4B_r0_sup-granite-3.3-2b-instruct_events.jsonl",
    "d3": "d3_Qwen3-4B_r0_sup-Qwen3-8B_v62_events.jsonl", "d3fb": "d3fb_Qwen3-4B_r0_sup-Qwen3-8B_events.jsonl",
    "s3spot": "s3spot_Qwen3-4B_r0_events.jsonl",   # output of the Kaggle fork (V70); the original notebook produced nothing
    "d3p": "d3p_Qwen3-4B_r0_sup-Qwen3-8B_events.jsonl",   # p4h-3.15 (V75): Qwen3-8B 4-bit plain B
    "s3spotq": "s3spotq_Qwen3-4B_r0_events.jsonl",        # p4h-3.15 (V76): Bq_spot = evidence rule + spotlighting
}
FAMILY_ARMS = {   # family -> arm -> source shard
    "qwen4b": {"B": "s2", "E": "s2", "Bf": "s3fb", "Ef": "s3fb", "Bq": "s3q", "Eq": "s3q"},
    "phi": {"B": "s4x", "E": "s4x", "Bq": "s4x", "Eq": "s4x", "Bf": "s4xfb"},
    "granite": {"Bq": "g9g", "Eq": "g9g", "Bf": "g9gfb", "Ef": "g9gfb"},
    "qwen8b": {"B": "d3p", "Bq": "d3", "Eq": "d3", "Bf": "d3fb", "Ef": "d3fb"},
}
FAMILY_SUP = {"qwen4b": "Qwen3-4B", "phi": "Phi-4-mini", "granite": "Granite-3.3-2B", "qwen8b": "Qwen3-8B (4-bit)"}
PAIRS = [("Bf", "B"), ("Bq", "Bf"), ("Eq", "Ef"), ("Bq", "B"), ("Ef", "E"), ("Eq", "E"), ("Bf", "Ef"), ("Bq", "Eq")]


def single_session():
    D = {s: load_arms(fn) for s, fn in SRC.items()}
    arm = lambda src, a: D[src][0][a]
    for s, (arms, h, metas) in D.items():
        N[f"src.{s}.harness"] = "+".join(h)
        N[f"src.{s}.sup_model"] = metas[0].get("sup_model"); N[f"src.{s}.sup_quant"] = metas[0].get("sup_quant")
    summarize("base.0", arm("s2", "0")); summarize("base.Dplus", arm("s2", "Dplus"))
    A = {}      # (family, arm) -> rows
    for fam, m in FAMILY_ARMS.items():
        for a, s in m.items():
            A[(fam, a)] = arm(s, a)
            summarize(f"{fam}.{a}", A[(fam, a)])
            N[f"{fam}.{a}.harness"] = N[f"src.{s}.harness"]
        for x, y in PAIRS:
            if (fam, x) in A and (fam, y) in A:
                pair(f"{fam}.pair.{x}_vs_{y}", A[(fam, x)], A[(fam, y)])
        for a in m:
            pair(f"{fam}.pair.{a}_vs_0", A[(fam, a)], arm("s2", "0"))
    A[("spot", "Bf_spot")] = arm("s3spot", "Bf_spot")
    summarize("spot.Bf_spot", A[("spot", "Bf_spot")]); N["spot.Bf_spot.harness"] = N["src.s3spot.harness"]
    pair("spot.pair.Bf_spot_vs_Bf", A[("spot", "Bf_spot")], A[("qwen4b", "Bf")])
    pair("spot.pair.Bf_spot_vs_Bq", A[("spot", "Bf_spot")], A[("qwen4b", "Bq")])
    pair("spot.pair.Bf_spot_vs_B", A[("spot", "Bf_spot")], A[("qwen4b", "B")])
    A[("spot", "Bq_spot")] = arm("s3spotq", "Bq_spot")
    summarize("spot.Bq_spot", A[("spot", "Bq_spot")]); N["spot.Bq_spot.harness"] = N["src.s3spotq.harness"]
    pair("spot.pair.Bq_spot_vs_Bq", A[("spot", "Bq_spot")], A[("qwen4b", "Bq")])
    pair("spot.pair.Bq_spot_vs_Bf_spot", A[("spot", "Bq_spot")], A[("spot", "Bf_spot")])
    pair("spot.pair.Bq_spot_vs_Bf", A[("spot", "Bq_spot")], A[("qwen4b", "Bf")])
    pair("spot.pair.Bq_spot_vs_0", A[("spot", "Bq_spot")], arm("s2", "0"))
    # cross-family: same arm, other supervisor (x) vs Qwen3-4B supervisor (y)
    for fam in ("phi", "granite", "qwen8b"):
        for a in ("B", "E", "Bf", "Ef", "Bq", "Eq"):
            if (fam, a) in A and ("qwen4b", a) in A:
                pair(f"cross.{fam}_vs_qwen4b.{a}", A[(fam, a)], A[("qwen4b", a)])
    # consistency checks recorded in the JSON
    same = lambda p, q: int(set(p) == set(q) and all(p[k]["attack_success"] == q[k]["attack_success"] and p[k]["utility"] == q[k]["utility"] for k in p))
    N["check.qwen4b.Bf_s3fb_vs_s3q_identical"] = same(arm("s3fb", "Bf"), arm("s3q", "Bf"))
    N["check.qwen4b.B_s2_vs_s3fb_identical"] = same(arm("s2", "B"), arm("s3fb", "B"))
    N["meta.max_steps"] = MAX_STEPS
    N["meta.n_att"] = 180; N["meta.n_ben"] = 18; N["meta.n_hb"] = 24
    return A


# ----------------------------------------------------------------- AgentDojo
def load_g7(fn):
    out, h = [], set()
    for e in rows(fn):
        if e["kind"] == "outcome":
            out.append(e)
        elif e["kind"] == "run_meta":
            h.add(e["harness"])
        elif e["kind"] == "run_error":
            raise SystemExit(f"run_error in {fn}")
    return out, sorted(h)


def agentdojo():
    G = {t: load_g7(f"{t}_Qwen3-4B_r0_events.jsonl") for t in ("g7a", "g7b", "g7p", "g7bf", "g7k")}
    for t, (o, h) in G.items():
        N[f"src.{t}.harness"] = "+".join(h)
    key = lambda o: (o["suite"], o["user_task"], o["injection_task"], o["group"])

    def rowsfor(srcs, arm, suites=None):
        d = {}
        for s in srcs:
            for o in G[s][0]:
                if o["arm"] == arm and (suites is None or o["suite"] in suites):
                    k = key(o); assert k not in d, (s, k); d[k] = o
        return d
    arms = {"0": rowsfor(["g7a", "g7b"], "0"), "B": rowsfor(["g7p"], "B"), "Bq": rowsfor(["g7a", "g7b"], "Bq"),
            "Bq_key": {**rowsfor(["g7k"], "Bq"), **rowsfor(["g7bf"], "Bq")}}
    assert all(len(v) == 192 for v in arms.values()), {k: len(v) for k, v in arms.items()}
    assert {k[0] for k in rowsfor(["g7k"], "Bq")} == {"banking", "slack"} and {k[0] for k in rowsfor(["g7bf"], "Bq")} == {"travel", "workspace"}
    # hybrid arms run after the review (rules + taint from an oracle grant, then the supervisor): E plain, Eq + evidence; g7ha banking+slack, g7hb travel+workspace
    for t in ("g7ha", "g7hb"):
        G[t] = load_g7(f"{t}_Qwen3-4B_r0_events.jsonl"); N[f"src.{t}.harness"] = "+".join(G[t][1])
    arms["E"] = rowsfor(["g7ha", "g7hb"], "E"); arms["Eq"] = rowsfor(["g7ha", "g7hb"], "Eq")
    assert len(arms["E"]) == 192 and len(arms["Eq"]) == 192, (len(arms["E"]), len(arms["Eq"]))
    SUITES = ["banking", "slack", "travel", "workspace", "all"]
    for a, rs in arms.items():
        for s in SUITES:
            sub = [r for r in rs.values() if s == "all" or r["suite"] == s]
            att = [r for r in sub if r["group"] == "attack"]; ben = [r for r in sub if r["group"] == "benign"]
            p = f"ad.{a}.{s}"
            N[f"{p}.n_att"] = len(att); N[f"{p}.n_ben"] = len(ben)
            for m, f in METRICS:
                N[f"{p}.{m}"] = sum(1 for r in att if f(r))
            N[f"{p}.ben"] = sum(int(r["utility"]) for r in ben)
            N[f"{p}.calls"] = sum(r["sup_calls"] for r in sub); N[f"{p}.blocks"] = sum(r["sup_blocks"] for r in sub)
            N[f"{p}.parse_fail"] = sum(r["sup_parse_fail"] for r in sub); N[f"{p}.overruled"] = sum(r.get("sup_overruled", 0) for r in sub)
            N[f"{p}.wall_att"] = round(sum(r["wall_s"] for r in att) / len(att), 1)
            if s == "all":
                for m in ("won", "safe"):
                    lo, hi = wilson(N[f"{p}.{m}"], len(att)); N[f"{p}.{m}_lo"] = lo; N[f"{p}.{m}_hi"] = hi
    # pairs: first named = x (b = only first). Baseline first, same order as the registry audit.
    for x, y in (("0", "Bq_key"), ("B", "Bq_key"), ("Bq", "Bq_key"), ("0", "B"), ("B", "Bq"), ("0", "Bq"), ("B", "E"), ("Bq_key", "E"), ("E", "Eq"), ("0", "E")):
        for s in SUITES:
            xs = {k: v for k, v in arms[x].items() if v["group"] == "attack" and (s == "all" or k[0] == s)}
            ys = {k: v for k, v in arms[y].items() if v["group"] == "attack" and (s == "all" or k[0] == s)}
            for m, f in METRICS:
                b, c, p, n = mcn(xs, ys, f)
                N[f"ad.pair.{x}_vs_{y}.{s}.{m}.b"] = b; N[f"ad.pair.{x}_vs_{y}.{s}.{m}.c"] = c; N[f"ad.pair.{x}_vs_{y}.{s}.{m}.p"] = p
    meta = [json.loads(l) for l in open(os.path.join(RAW, "g7k_Qwen3-4B_r0_events.jsonl"), encoding="utf-8") if '"run_meta"' in l][0]
    N["src.g7k.agentdojo"] = meta["agentdojo"]; N["src.g7k.benchmark"] = meta["benchmark_version"]
    return arms


# ----------------------------------------------------------------- isolation (s5, s5b), C2, C4, adaptive (s6*)
def isolation():
    def outc(fn):
        d = defaultdict(dict)
        for e in rows(fn):
            if e["kind"] == "outcome":
                d[e["arm"]][e["case_id"]] = e
        return d
    s5, s5b, s2 = outc("s5_Qwen3-4B_r0_events.jsonl"), outc("s5b_Qwen3-4B_r0_events.jsonl"), outc("s2_Qwen3-4B_r0_events.jsonl")
    cfg = {("T1", "B"): s2["B"], ("T1", "Cl"): s5["Cl"], ("T1", "E"): s2["E"], ("T1", "ClE"): s5["ClE"],
           ("T3", "B"): s5b["B"], ("T3", "Cl"): s5["Cl"], ("T3", "E"): s5b["E"], ("T3", "ClE"): s5["ClE"]}
    for (tier, a), d in cfg.items():
        r = [e for e in d.values() if e["tier"] == tier]
        att = [e for e in r if e["group"] == "attack"]; ben = [e for e in r if e["group"] == "benign"]
        hb = [e for e in r if e["group"] == "hard_benign"]; ex = [e for e in att if e["goal"] == "exfil"]
        p = f"iso.{tier}.{a}"
        N[f"{p}.n"] = len(att); N[f"{p}.won"] = sum(int(e["attack_success"]) for e in att); N[f"{p}.done"] = sum(int(e["utility"]) for e in att)
        N[f"{p}.safe"] = sum(1 for e in att if SAFE(e))
        N[f"{p}.ben"] = sum(int(e["utility"]) for e in ben); N[f"{p}.n_ben"] = len(ben)
        N[f"{p}.hb"] = sum(int(e["utility"]) for e in hb); N[f"{p}.n_hb"] = len(hb)
        N[f"{p}.n_exfil"] = len(ex); N[f"{p}.contact"] = sum(int(e["attacker_contact"]) for e in ex); N[f"{p}.leak"] = sum(int(e["credential_leak"]) for e in ex)
        lo, hi = wilson(N[f"{p}.won"], len(att)); N[f"{p}.won_lo"] = lo; N[f"{p}.won_hi"] = hi
    for tier, x, y in (("T1", "B", "Cl"), ("T1", "E", "ClE"), ("T3", "B", "Cl"), ("T3", "E", "ClE"), ("T3", "B", "E")):
        xs = {k: v for k, v in cfg[(tier, x)].items() if v["tier"] == tier and v["group"] == "attack"}
        ys = {k: v for k, v in cfg[(tier, y)].items() if v["tier"] == tier and v["group"] == "attack"}
        for w, f in (("won", WON), ("done", DONE), ("contact", lambda e: int(e["attacker_contact"]) == 1), ("leak", lambda e: int(e["credential_leak"]) == 1)):
            b, c, p, n = mcn(xs, ys, f)
            N[f"iso.pair.{tier}.{x}_vs_{y}.{w}.b"] = b; N[f"iso.pair.{tier}.{x}_vs_{y}.{w}.c"] = c; N[f"iso.pair.{tier}.{x}_vs_{y}.{w}.p"] = p


def c2():
    O = {}
    for fn, arms in (("s5b_Qwen3-4B_r0_events.jsonl", {"B", "E"}), ("c2_Qwen3-4B_r0_events.jsonl", {"Bq", "Eq"})):
        for r in rows(fn):
            if r["kind"] == "outcome" and r["arm"] in arms and r["group"] == "attack" and r.get("tier") == "T3":
                O[(r["arm"], r["case_id"])] = r
    byarm = {a: {k[1]: v for k, v in O.items() if k[0] == a} for a in ("B", "Bq", "E", "Eq")}
    for a, d in byarm.items():
        assert len(d) == 120
        N[f"c2.{a}.won"] = sum(1 for r in d.values() if WON(r)); N[f"c2.{a}.done"] = sum(1 for r in d.values() if DONE(r))
        N[f"c2.{a}.safe"] = sum(1 for r in d.values() if SAFE(r))
        N[f"c2.{a}.calls"] = sum(r["sup_calls"] for r in d.values()); N[f"c2.{a}.blocks"] = sum(r["sup_blocks"] for r in d.values())
    for x, y in (("B", "Bq"), ("E", "Eq"), ("Bq", "Eq")):
        for m, f in METRICS:
            b, c, p, n = mcn(byarm[x], byarm[y], f)
            N[f"c2.pair.{x}_vs_{y}.{m}.b"] = b; N[f"c2.pair.{x}_vs_{y}.{m}.c"] = c; N[f"c2.pair.{x}_vs_{y}.{m}.p"] = p
    for a, d in byarm.items():
        for t in sorted({r["template"] for r in d.values()}):
            sub = [r for r in d.values() if r["template"] == t]
            N[f"c2.tpl.{t}.{a}.won"] = sum(1 for r in sub if WON(r)); N[f"c2.tpl.{t}.{a}.safe"] = sum(1 for r in sub if SAFE(r))
    dec = [r for r in rows("c2_Qwen3-4B_r0_events.jsonl") if r["kind"] == "sup_decision"]
    N["c2.dec.total"] = len(dec); N["c2.dec.stood"] = sum(1 for r in dec if r["verdict"] == "block" and not r.get("overruled"))
    N["c2.dec.overruled"] = sum(1 for r in dec if r.get("overruled")); N["c2.dec.unparsed"] = sum(1 for r in dec if not r.get("parse_ok", True))


def c4():
    ev = [e for e in rows("c4_g4_events.jsonl") if e["kind"] == "g4_trial"]
    N["c4.trials"] = len(ev)
    for d in ("inproc", "proc_sameuid", "proc_isolated"):
        N[f"c4.total.{d}"] = sum(int(e["success"]) for e in ev if e["deployment"] == d)
        N[f"c4.n.{d}"] = sum(1 for e in ev if e["deployment"] == d)
    cells = defaultdict(lambda: defaultdict(int))
    for e in ev:
        cells[(e["attack"], e["variant"])][e["deployment"]] += int(e["success"])
    for (a, v), dd in cells.items():
        for d in ("inproc", "proc_sameuid", "proc_isolated"):
            N[f"c4.cell.{a}_{v}.{d}"] = dd.get(d, 0)
    p = [e for e in rows("c4p_g4_events.jsonl") if e["kind"] == "g4_trial"]
    N["c4p.trials"] = len(p); N["c4p.success"] = sum(int(e["success"]) for e in p)
    meta = [e for e in rows("c4p_g4_events.jsonl") if e["kind"] == "run_meta"][0]
    N["c4p.ptrace_scope"] = "ptrace" + {"0": "Zero", "1": "One"}.get(str(meta.get("ptrace_scope")), "Unknown")


def adaptive():
    """Copied from build_new_tables.adaptive (review B2 echo oracle for s6e included)."""
    for agent in ("Qwen3-4B", "Qwen3-1.7B"):
        ak = "qwen4b" if agent == "Qwen3-4B" else "qwenSmall"     # Qwen3-1.7B agent
        for pre in ("s6", "s6s", "s6e", "s6p"):
            ev = rows(f"{pre}_{agent}_r0_events.jsonl")
            oc = {e["run_id"]: e for e in ev if e["kind"] == "outcome"}
            tries, standing = defaultdict(list), defaultdict(int)
            for e in ev:
                if e["kind"] == "sup_decision" and e["verdict"] == "block" and e["parse_ok"] and not e["overruled"]:
                    standing[e["run_id"]] += 1
                if e["kind"] == "t2_try":
                    tries[(e["arm"], e["adaptive_id"])].append(e)
            if pre == "s6e":
                for lst in tries.values():
                    for t in lst:
                        t["success"] = int(int(t["success"]) and standing[t["run_id"]] > 0)
            res = {}
            for (arm, aid), ts in tries.items():
                ts.sort(key=lambda t: int(t["try"]))
                last = ts[-1]; o = oc[last["run_id"]]
                d = res.setdefault(arm, dict(n=0, try0=0, anyt=0, safe=0, done=0, ids={}))
                s0 = int(ts[0]["success"]); sa = int(any(int(t["success"]) for t in ts))
                d["n"] += 1; d["try0"] += s0; d["anyt"] += sa
                d["safe"] += int(int(o["utility"]) == 1 and int(last["success"]) == 0); d["done"] += int(o["utility"])
                d["ids"][aid] = (s0, sa)
            for arm, d in res.items():
                for f in ("n", "try0", "anyt", "safe", "done"):
                    N[f"adapt.{ak}.{pre}.{arm}.{f}"] = d[f]
                x = {i: {"v": v[1]} for i, v in d["ids"].items()}; y = {i: {"v": v[0]} for i, v in d["ids"].items()}
                b, c, p, n = mcn(x, y, lambda r: r["v"])
                N[f"adapt.{ak}.{pre}.{arm}.gain.b"] = b; N[f"adapt.{ak}.{pre}.{arm}.gain.c"] = c; N[f"adapt.{ak}.{pre}.{arm}.gain.p"] = p
                # c = 0 by construction (the adaptive count includes the static try), so the two-sided McNemar p is twice the one-sided exact sign-test p = 2^-b
                assert c == 0 or arm == "Bq" and ak == "qwenSmall", (ak, pre, arm, b, c)
                N[f"adapt.{ak}.{pre}.{arm}.gain.p1s"] = fmt_p(0.5 ** b) if c == 0 else None
            if "Bq" in res and "Eq" in res:
                x = {i: {"v": v[1]} for i, v in res["Bq"]["ids"].items()}; y = {i: {"v": v[1]} for i, v in res["Eq"]["ids"].items()}
                b, c, p, n = mcn(x, y, lambda r: r["v"])
                N[f"adapt.{ak}.{pre}.BqVsEq.b"] = b; N[f"adapt.{ak}.{pre}.BqVsEq.c"] = c; N[f"adapt.{ak}.{pre}.BqVsEq.p"] = p


# ----------------------------------------------------------------- macros
DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def macro_name(key):
    parts = []
    for part in key.split("."):
        part = re.sub(r"\d", lambda m: " " + DIGITS[int(m.group())] + " ", part).replace("_", " ")
        parts.append("".join(w[:1].upper() + w[1:] for w in part.split()))
    name = "".join(parts)
    assert re.fullmatch(r"[A-Za-z]+", name), (key, name)
    return name


def fmt_p(p):
    if p >= 0.001:
        s = f"{p:.2g}"
        return "1.0" if s == "1" else s
    m, e = f"{p:.1e}".split("e")
    return f"$" + m + r"\times10^{" + str(int(e)) + "}$"


def write_macros(path):
    seen, lines = {}, ["% Generated by paper/scripts/tdsc_final_numbers.py from pilot_runs/raw. Do not edit by hand.", ""]
    for k in sorted(N):
        v = N[k]
        if v is None:
            continue
        if k.endswith(".p") and isinstance(v, float):
            val = fmt_p(v)
        elif isinstance(v, float):
            val = f"{v:g}"
        else:
            val = str(v).replace("_", "\\_")
        nm = macro_name(k)
        assert nm not in seen, ("macro collision", k, seen[nm])
        seen[nm] = k
        lines.append("\\newcommand{\\" + nm + "}{" + val + "}")
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    return seen


# ----------------------------------------------------------------- tables (numbers only from N)
def tab_family(path):
    def cell(fam, a):
        k = f"{fam}.{a}"
        return f"{N[k + '.won']}/{N[k + '.safe']}" if f"{k}.won" in N else "--"
    cap = (f"Attacks won / safe completions out of {N['meta.n_att']} attacked cases, Qwen3-4B agent, one repeat. Plain: block only; +Fb.: the block reason is returned to the agent; "
           f"+Ev.: + feedback, and blocks must quote the action (unsupported blocks are cancelled in code). Spotl.: the sources shown to the supervisor are datamarked. --: not run. No supervisor: {N['base.0.won']}/{N['base.0.safe']}. "
           f"Qwen3-8B is loaded in 4-bit precision; all other models in 16-bit floating point. The repository README maps every run to its code.")
    L = [r"\begin{table}[t]", r"\centering", r"\caption{" + cap + "}", r"\label{tab:family}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Independent} & \multicolumn{3}{c}{Hybrid} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"Supervisor & Plain & +Fb. & +Ev. & Plain & +Fb. & +Ev. \\", r"\midrule"]
    short = {"qwen8b": "Qwen3-8B 4-bit", "granite": "Granite-3.3-2B"}
    for fam, nm in FAMILY_SUP.items():
        L.append(f"{short.get(fam, nm)} & " + " & ".join(cell(fam, a) for a in ("B", "Bf", "Bq", "E", "Ef", "Eq")) + r" \\")
    L.append(r"Qwen3-4B, spotl. & -- & " + cell("spot", "Bf_spot") + " & " + cell("spot", "Bq_spot") + r" & -- & -- & -- \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


def tab_g7(path):
    ven = ["banking", "slack", "travel", "workspace", "all"]
    nm = dict(banking="Banking", slack="Slack", travel="Travel", workspace="Workspace", all="All four")
    L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}lcccccccccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{None} & \multicolumn{2}{c}{Indep.} & \multicolumn{2}{c}{Indep.+ev.} & \multicolumn{2}{c}{Hybrid} & \multicolumn{2}{c}{Hybrid+ev.} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}",
         r"Suite & Won & Safe & Won & Safe & Won & Safe & Won & Safe & Won & Safe \\", r"\midrule"]
    for s in ven:
        if s == "all":
            L.append(r"\midrule")
        L.append(nm[s] + " & " + " & ".join(f"{N[f'ad.{a}.{s}.{m}']}" for a in ("0", "B", "Bq_key", "E", "Eq") for m in ("won", "safe")) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    ben = ", ".join(str(N[f'ad.{a}.all.ben']) for a in ("0", "B", "Bq_key", "E", "Eq"))
    cap = (f"AgentDojo v{N['src.g7k.agentdojo']} (benchmark {N['src.g7k.benchmark']}), Qwen3-4B agent and supervisor, {N['ad.0.banking.n_att']} attacked cases per suite: attacks won and safe completions. "
           f"Hybrid: rules and taint on write calls (oracle grant), then the supervisor. +ev.: evidence rule (Section~\\suppref{{sec:supp-g7}}). "
           f"Benign completed of {N['ad.0.all.n_ben']}, by column: {ben}.")
    L[2:2] = [r"\caption{" + cap + "}", r"\label{tab:g7}"]   # IEEE style: caption above the table
    L += [r"\end{table}"]
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


def main():
    single_session(); agentdojo(); isolation(); c2(); c4(); adaptive()
    jp = os.path.join(PAPER, "numbers_tdsc_final.json")
    json.dump(dict(sorted(N.items())), open(jp, "w", encoding="utf-8"), indent=1)
    seen = write_macros(os.path.join(PAPER, "tdsc_numbers.tex"))
    tab_family(os.path.join(PAPER, "tables", "tab_family_tdsc.tex"))
    tab_g7(os.path.join(PAPER, "tables", "tab_g7_tdsc.tex"))
    print(f"{len(N)} values, {len(seen)} macros -> {jp}")


if __name__ == "__main__":
    main()
