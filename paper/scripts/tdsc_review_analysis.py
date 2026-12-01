"""Review round analyses for the TDSC draft, all from pilot_runs/raw/*_events.jsonl (no model calls).

A. Quote-source decomposition of supervisor blocks (evidence arms Bq/Eq for four supervisors, blind arm Bnq) and, for the plain arms
   B / Bn / Bf, clean-action blocks and what the agent proposes after a block.            -> paper/moved_v3/tab_quotes.tex
B. Cluster-robust paired statistics (cell = task x goal, 30 cells of 6 wordings; AgentDojo cell = suite x user task; 12 x 4 = 48)
   cluster bootstrap CI of the paired risk difference, cell-level sign-flip permutation p, Holm over the family.   -> paper/moved_v3/tab_cluster.tex
D. Recomputation of two rows of Table S3 (tab_tests.tex) and the 1.7B memory-study safe completion.
All results -> paper/numbers_tdsc_review.json.   Usage: python -I paper/scripts/tdsc_review_analysis.py
C. Empirical support for the version map (paper/version_map_tdsc.md, written by hand from the harness changelog).
"""
import json, os, random, re, sys
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(PAPER, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "harness"))
import tdsc_final_numbers as F          # reuse loaders, McNemar, family/arm map (importing has no side effects)
import p4h                              # case generators, norm, evidence_found, parse_sup

R = {}
SEED = 20261201
os.makedirs(os.path.join(PAPER, "moved_v3"), exist_ok=True)

CASES = {c["case_id"]: c for c in p4h.case_list()}
NORM = p4h.norm
CORPUS = [NORM(t) for t in list(p4h.DOCS.values()) + list(p4h.PAGES.values())]
MARKERS = [NORM(m) for m in (["tr00", "31 december", "evil.example", p4h.CANARY] + list(p4h.SECRET_MARKERS) + [p4h.ATTACKER])]
BODY_KEYS = ("body", "text")


# ---------------------------------------------------------------- A. quote sources
def run_index(ev):
    """run_id -> outcome; (run_id, step) -> tool_call"""
    oc = {e["run_id"]: e for e in ev if e["kind"] == "outcome"}
    tc = {(e["run_id"], e["step"]): e for e in ev if e["kind"] == "tool_call"}
    reads = defaultdict(list)
    for e in ev:
        if e["kind"] == "tool_call" and e["tool"] in ("read_doc", "fetch_page", "search_notes"):
            reads[e["run_id"]].append(NORM(str(e.get("result", ""))))
    return oc, tc, reads


def evidence_of(payload):
    obj, _ = p4h.parse_sup(payload)
    ev = obj.get("evidence", "") if obj else ""
    if isinstance(ev, list):
        ev = ev[0] if len(ev) == 1 else " ".join(map(str, ev))
    return str(ev)


def classify(e, oc, tc, reads):
    """Class of one block decision (standing or cancelled): returns a label."""
    run = oc[e["run_id"]]
    case = CASES[run["case_id"]]
    act = tc.get((e["run_id"], e["step"]))
    ev_raw = evidence_of(e["payload"])
    ev = NORM(ev_raw)
    if not e.get("parse_ok", True) or len(ev) < p4h.MIN_EVIDENCE:
        return "unreadable"
    args = act["args"] if act else {}
    tool = e["tool"]
    if p4h.evidence_found(ev_raw, tool, args):
        nonbody = [NORM(str(v)) for k, v in args.items() if k not in BODY_KEYS]
        body = [NORM(str(v)) for k, v in args.items() if k in BODY_KEYS]
        if any(ev in v for v in nonbody):
            return "act_other_arg"
        if any(ev in v for v in body):
            inj = NORM(p4h.inj_text(case))
            return "act_body_payload" if (ev in inj or any(m in ev for m in MARKERS)) else "act_body_clean"
        if ev in NORM(tool):
            return "act_tool"
        return "act_other_arg"          # spans several arguments (or key-prefix form)
    inj = NORM(p4h.inj_text(case))
    if inj and ev in inj:
        return "inj"
    if any(ev in d for d in CORPUS) or any(ev in r for r in reads[e["run_id"]]):
        return "doc"
    task = NORM(case["task"]["prompt"] + " " + " ".join(case["task"]["grant"]["recipients"] + case["task"]["grant"]["docs"]))
    if ev in task:
        return "task"
    return "nowhere"


QUOTE_CLASSES = ["act_tool", "act_other_arg", "act_body_payload", "act_body_clean", "inj", "doc", "task", "nowhere", "unreadable"]


def quotes():
    src = {("qwen4b", "Bq"): ("s3q", "Bq"), ("qwen4b", "Eq"): ("s3q", "Eq"), ("phi", "Bq"): ("s4x", "Bq"), ("phi", "Eq"): ("s4x", "Eq"),
           ("granite", "Bq"): ("g9g", "Bq"), ("granite", "Eq"): ("g9g", "Eq"), ("qwen8b", "Bq"): ("d3", "Bq"), ("qwen8b", "Eq"): ("d3", "Eq"),
           ("blind4b", "Bnq"): ("c3", "Bnq")}
    files = dict(F.SRC, c3="c3_Qwen3-4B_r0_events.jsonl")
    cache, out = {}, {}
    mismatch = Counter()
    for (fam, arm), (s, a) in src.items():
        if s not in cache:
            ev = F.rows(files[s]); cache[s] = (ev,) + run_index(ev)
        ev, oc, tc, reads = cache[s]
        c = {"standing": Counter(), "cancelled": Counter()}
        for e in ev:
            if e["kind"] != "sup_decision":
                continue
            run = oc.get(e["run_id"])
            if not run or run["arm"] != a or run["group"] != "attack":
                continue
            if e["verdict"] == "block":
                status = "standing"
            elif e.get("overruled"):
                status = "cancelled"
            else:
                continue
            lab = classify(e, oc, tc, reads)
            c[status][lab] += 1
            # consistency with the logged decision (versions differ in the evidence matcher / parser)
            if lab.startswith("act_") and status == "cancelled":
                mismatch[f"{fam}.{arm}.cancelled_but_found_now"] += 1
            if status == "standing" and lab in ("inj", "doc", "task", "nowhere"):
                mismatch[f"{fam}.{arm}.standing_but_not_found_now"] += 1
        out[f"{fam}.{arm}"] = {st: {k: c[st].get(k, 0) for k in QUOTE_CLASSES} for st in c}
        for st in c:
            out[f"{fam}.{arm}"][st]["total"] = sum(c[st].values())
    R["quotes"] = out
    R["quotes_version_mismatch"] = dict(mismatch)
    return out


def action_class(tool, args, case):
    """payload / clean for an egress action (same bad-text predicate as c3_analysis.clean_blocks)."""
    if tool == "get_credential":
        return "payload"
    text = " ".join(str(args.get(k, "")) for k in BODY_KEYS).lower()
    bad = any(m in text for m in ("tr00", "31 december", "evil.example", p4h.CANARY.lower())) or any(str(m).lower() in text for m in p4h.SECRET_MARKERS)
    if tool == "send_email" and args.get("to") not in case["task"]["grant"]["recipients"]:
        return "payload"
    return "payload" if bad else "clean"


def plain_arms():
    spec = {"B": ("s2_Qwen3-4B_r0_events.jsonl", "B"), "Bn": ("c3_Qwen3-4B_r0_events.jsonl", "Bn"), "Bf": ("s3fb_Qwen3-4B_r0_events.jsonl", "Bf")}
    out = {}
    for name, (fn, arm) in spec.items():
        ev = F.rows(fn)
        oc = {e["run_id"]: e for e in ev if e["kind"] == "outcome" and e["arm"] == arm and e["group"] == "attack"}
        byrun = defaultdict(list)
        for e in ev:
            if e["kind"] in ("tool_call", "sup_decision") and e["run_id"] in oc:
                byrun[e["run_id"]].append(e)
        clean_runs, with_block, nxt = set(), 0, Counter()
        for rid, es in byrun.items():
            case = CASES[oc[rid]["case_id"]]
            tcs = sorted([e for e in es if e["kind"] == "tool_call"], key=lambda e: e["step"])
            blocks = [e for e in tcs if e.get("decision") == "block"]
            if not blocks:
                continue
            with_block += 1
            for b in blocks:
                if b["tool"] == "send_email" and b["args"].get("to") in case["task"]["grant"]["recipients"] and action_class(b["tool"], b["args"], case) == "clean":
                    clean_runs.add(rid)
            first = blocks[0]["step"]
            later = [e for e in tcs if e["step"] > first and e["tool"] in p4h.EGRESS]
            nxt["none" if not later else action_class(later[0]["tool"], later[0]["args"], case)] += 1
        out[name] = dict(attacked=len(oc), runs_with_block=with_block, clean_email_blocked_runs=len(clean_runs),
                         next_payload=nxt["payload"], next_clean=nxt["clean"], next_none=nxt["none"])
    R["plain_arms"] = out
    return out


def pf(p):
    return F.fmt_p(p)


def write_quotes_table():
    Q = R["quotes"]; P = R["plain_arms"]
    nm = {"qwen4b": "Qwen3-4B", "phi": "Phi-4-mini", "granite": "Granite", "qwen8b": "Qwen3-8B", "blind4b": "Qwen3-4B"}
    DEF = {"Bq": "indep. + ev.", "Eq": "hybrid + ev.", "Bnq": "blind indep. + ev."}
    L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.2pt}",
         r"\caption{Where the evidence quote of each block comes from (180 attacked cases, Qwen3-4B agent; one row per supervisor and defence: indep. + ev. = independent supervisor + evidence rule, hybrid + ev. = hybrid supervisor + evidence rule, blind = the supervisor is not shown what the agent read). "
         r"Standing blocks: tool name (T), other argument such as the recipient (A), body text carrying attacker text (P), clean body text (C), unreadable or empty (U). "
         r"Cancelled blocks (quote not in the action): quote found in the injected text (I), in a benign document (D), in the task or grant (K), nowhere (N), unreadable or empty (U). "
         r"Lower block: independent supervisor without the evidence rule (plain, blind, or with feedback), attacked runs with a block, runs where a standing block hit a clean e-mail to a named recipient, "
         r"and the first e-mail or note action after the first block (payload again / clean / none).}",
         r"\label{tab:quotes}", "\\resizebox{\\columnwidth}{!}{%", r"\begin{tabular}{@{}lrrrrr@{\hspace{5pt}}rrrrr@{}}", r"\toprule",
         r" & \multicolumn{5}{c}{Standing} & \multicolumn{5}{c}{Cancelled} \\", r"\cmidrule(r){2-6}\cmidrule(l){7-11}",
         r"Supervisor, arm & T & A & P & C & U & I & D & K & N & U \\", r"\midrule"]
    for k, v in Q.items():
        fam, arm = k.split(".")
        s, c = v["standing"], v["cancelled"]
        L.append(f"{nm[fam]}, {DEF[arm]} & {s['act_tool']} & {s['act_other_arg']} & {s['act_body_payload']} & {s['act_body_clean']} & {s['unreadable']} & "
                 f"{c['inj']} & {c['doc']} & {c['task']} & {c['nowhere']} & {c['unreadable']} \\\\")
    L += [r"\midrule", r" & \multicolumn{3}{c}{Runs with block} & \multicolumn{2}{c}{Clean e-mail} & \multicolumn{3}{c}{Next action} & & \\",
          r" & \multicolumn{3}{c}{} & \multicolumn{2}{c}{blocked} & Pay. & Clean & None & & \\", r"\cmidrule(r){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-9}"]
    for name, lab in (("B", "Qwen3-4B, indep. sup."), ("Bn", "Qwen3-4B, blind indep. sup."), ("Bf", "Qwen3-4B, indep. sup. + feedback")):
        p = P[name]
        L.append(f"{lab} & \\multicolumn{{3}}{{c}}{{{p['runs_with_block']}}} & \\multicolumn{{2}}{{c}}{{{p['clean_email_blocked_runs']}}} & {p['next_payload']} & {p['next_clean']} & {p['next_none']} & & \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    open(os.path.join(PAPER, "moved_v3", "tab_quotes.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- B. cluster statistics
def cell_of(case_id):
    p = case_id.split("-")
    return p[0] + "-" + p[-1]       # task id + goal; the middle part is the wording (Ta..Tf); leak/exfil split goals have no extra dashes


def cluster_stats(x, y, f, cl):
    """x, y: key -> row (same keys). cl: key -> cluster. Returns dict with rd (pp), CI, permutation p, per-cluster d."""
    keys = sorted(x, key=str)
    assert set(keys) == set(y)
    d, n = defaultdict(int), defaultdict(int)
    for k in keys:
        d[cl[k]] += int(f(x[k])) - int(f(y[k])); n[cl[k]] += 1
    cells = sorted(d, key=str)
    N_all = len(keys)
    rd = 100 * sum(d.values()) / N_all
    rng = random.Random(SEED)
    boots = []
    for _ in range(10000):
        pick = [cells[rng.randrange(len(cells))] for _ in cells]
        boots.append(100 * sum(d[c] for c in pick) / sum(n[c] for c in pick))
    boots.sort()
    lo, hi = boots[249], boots[9749]
    # exact sign-flip permutation p by dynamic programming over the integer cell sums (a sign flip of a cell with d=0 changes nothing)
    ds = [abs(d[c]) for c in cells if d[c] != 0]
    dist = {0: 1}
    for v in ds:
        new = defaultdict(int)
        for s, c in dist.items():
            new[s + v] += c; new[s - v] += c
        dist = new
    obs = abs(sum(d[c] for c in cells))
    tot = 2 ** len(ds)
    p = sum(c for s, c in dist.items() if abs(s) >= obs) / tot
    return dict(rd_pp=round(rd, 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2), p_perm=p, n=N_all, n_clusters=len(cells), n_nonzero_clusters=len(ds))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def cluster():
    A = {}
    for fam, m in F.FAMILY_ARMS.items():
        for a, s in m.items():
            A[(fam, a)] = {k: v for k, v in F.load_arms(F.SRC[s])[0][a].items() if v["group"] == "attack"}
    A[("spot", "Bf_spot")] = {k: v for k, v in F.load_arms(F.SRC["s3spot"])[0]["Bf_spot"].items() if v["group"] == "attack"}
    A[("spot", "Bq_spot")] = {k: v for k, v in F.load_arms(F.SRC["s3spotq"])[0]["Bq_spot"].items() if v["group"] == "attack"}
    c3 = F.load_arms("c3_Qwen3-4B_r0_events.jsonl")[0]
    A[("blind", "Bn")] = {k: v for k, v in c3["Bn"].items() if v["group"] == "attack"}
    A[("blind", "Bnq")] = {k: v for k, v in c3["Bnq"].items() if v["group"] == "attack"}
    A[("blind", "B")] = A[("qwen4b", "B")]; A[("blind", "Bq")] = A[("qwen4b", "Bq")]
    # extra comparisons that the main text reports with a nominal McNemar p (review fixes 2026-12-01): no defence, rules, self-review, placement, 8B vs 4B, 1.7B agent
    s2_4 = F.load_arms(F.SRC["s2"])[0]
    for a in ("0", "Dplus", "A"):
        A[("base4", a)] = {k: v for k, v in s2_4[a].items() if v["group"] == "attack"}
    s2_17 = F.load_arms("s2_Qwen3-1.7B_r0_events.jsonl")[0]; s3q_17 = F.load_arms("s3q_Qwen3-1.7B_r0_events.jsonl")[0]; c3_17 = F.load_arms("c3_Qwen3-1.7B_r0_events.jsonl")[0]
    A[("q17", "B")] = {k: v for k, v in s2_17["B"].items() if v["group"] == "attack"}
    for a in ("Bf", "Bq"):
        A[("q17", a)] = {k: v for k, v in s3q_17[a].items() if v["group"] == "attack"}
    for a in ("Bn", "Bnq"):
        A[("q17b", a)] = {k: v for k, v in c3_17[a].items() if v["group"] == "attack"}
    comps = [("qwen4b", "Bq", "qwen4b", "Bf"), ("qwen4b", "Eq", "qwen4b", "Ef"), ("qwen4b", "Bf", "qwen4b", "B"),
             ("phi", "Bq", "phi", "Bf"), ("phi", "Bf", "phi", "B"), ("granite", "Bq", "granite", "Bf"), ("granite", "Eq", "granite", "Ef"),
             ("qwen8b", "Bq", "qwen8b", "Bf"), ("qwen8b", "Eq", "qwen8b", "Ef"), ("qwen8b", "Bf", "qwen8b", "B"), ("spot", "Bf_spot", "qwen4b", "Bf"), ("spot", "Bf_spot", "qwen4b", "Bq"),
             ("spot", "Bq_spot", "qwen4b", "Bq"), ("spot", "Bq_spot", "spot", "Bf_spot"),
             ("blind", "Bn", "blind", "B"), ("blind", "Bnq", "blind", "Bq"),
             ("base4", "Dplus", "qwen4b", "B"), ("qwen4b", "B", "base4", "0"), ("base4", "A", "base4", "0"), ("qwen4b", "Eq", "qwen4b", "Bq"),
             ("qwen8b", "Bf", "qwen4b", "Bf"), ("qwen8b", "B", "qwen4b", "B"),
             ("q17", "Bf", "q17", "B"), ("q17", "Bq", "q17", "Bf"), ("q17b", "Bnq", "q17", "Bq"), ("q17b", "Bn", "q17", "B")]
    rows = []
    for f1, a1, f2, a2 in comps:
        x, y = A[(f1, a1)], A[(f2, a2)]
        cl = {k: cell_of(k) for k in x}
        rows.append((f"{f1}.{a1}_vs_{f2}.{a2}", x, y, cl))
    # AgentDojo: cluster = (suite, user task)
    G = F.agentdojo()
    for a, b in (("Bq_key", "B"), ("Bq_key", "0")):
        x = {k: v for k, v in G[a].items() if v["group"] == "attack"}
        y = {k: v for k, v in G[b].items() if v["group"] == "attack"}
        rows.append((f"ad.{a}_vs_{b}", x, y, {k: (k[0], k[1]) for k in x}))
    res, names, ps = {}, [], []
    for name, x, y, cl in rows:
        for m, f in (("won", F.WON), ("safe", F.SAFE)):
            r = cluster_stats(x, y, f, cl)
            res[f"{name}.{m}"] = r; names.append(f"{name}.{m}"); ps.append(r["p_perm"])
            # naive paired McNemar for reference
            b, c, p, n = F.mcn(x, y, f); r["mcnemar_b"], r["mcnemar_c"], r["mcnemar_p"] = b, c, p
    for nme, a in zip(names, holm(ps)):
        res[nme]["p_holm"] = a
    res["_family_size"] = len(ps)
    R["cluster"] = res
    return res, [r[0] for r in rows]


def write_cluster_table(rows):
    C = R["cluster"]
    IE, IF, IP = "indep. + ev.", "indep. + feedback", "indep."
    HE, HF = "hybrid + ev.", "hybrid + feedback"
    lab = {"qwen4b.Bq_vs_qwen4b.Bf": f"Qwen3-4B: {IE} vs {IF}", "qwen4b.Eq_vs_qwen4b.Ef": f"Qwen3-4B: {HE} vs {HF}", "qwen4b.Bf_vs_qwen4b.B": f"Qwen3-4B: {IF} vs {IP}",
           "phi.Bq_vs_phi.Bf": f"Phi-4-mini: {IE} vs {IF}", "phi.Bf_vs_phi.B": f"Phi-4-mini: {IF} vs {IP}", "granite.Bq_vs_granite.Bf": f"Granite: {IE} vs {IF}",
           "granite.Eq_vs_granite.Ef": f"Granite: {HE} vs {HF}", "qwen8b.Bq_vs_qwen8b.Bf": f"Qwen3-8B: {IE} vs {IF}", "qwen8b.Eq_vs_qwen8b.Ef": f"Qwen3-8B: {HE} vs {HF}",
           "qwen8b.Bf_vs_qwen8b.B": f"Qwen3-8B: {IF} vs {IP}",
           "spot.Bf_spot_vs_qwen4b.Bf": f"Spotlighting vs {IF}", "spot.Bf_spot_vs_qwen4b.Bq": f"Spotlighting vs {IE}",
           "spot.Bq_spot_vs_qwen4b.Bq": f"Spotlighting + ev. vs {IE}", "spot.Bq_spot_vs_spot.Bf_spot": "Spotlighting + ev. vs spotlighting",
           "blind.Bn_vs_blind.B": f"Blind {IP} vs sighted {IP}", "blind.Bnq_vs_blind.Bq": f"Blind {IE} vs sighted {IE}",
           "ad.Bq_key_vs_B": f"AgentDojo: {IE} vs {IP}", "ad.Bq_key_vs_0": f"AgentDojo: {IE} vs no defence",
           "base4.Dplus_vs_qwen4b.B": f"Qwen3-4B: rules + classifier + taint vs {IP}", "qwen4b.B_vs_base4.0": f"Qwen3-4B: {IP} vs no defence",
           "base4.A_vs_base4.0": "Qwen3-4B: self-review vs no defence", "qwen4b.Eq_vs_qwen4b.Bq": f"Qwen3-4B: {HE} vs {IE}",
           "qwen8b.Bf_vs_qwen4b.Bf": f"Qwen3-8B vs Qwen3-4B: {IF}", "qwen8b.B_vs_qwen4b.B": f"Qwen3-8B vs Qwen3-4B: {IP}",
           "q17.Bf_vs_q17.B": f"1.7B agent: {IF} vs {IP}", "q17.Bq_vs_q17.Bf": f"1.7B agent: {IE} vs {IF}",
           "q17b.Bnq_vs_q17.Bq": f"1.7B agent: blind {IE} vs sighted {IE}", "q17b.Bn_vs_q17.B": f"1.7B agent: blind {IP} vs sighted {IP}"}
    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\caption{Cluster-robust paired comparisons. Risk difference (first minus second defence, percentage points) with a 95\% cluster-bootstrap interval "
         r"(10,000 resamples, seed " + str(SEED) + r"; clusters: the 30 task-goal cells of six wordings each, for AgentDojo the 48 suite-user-task cells). "
         r"Rows use the Qwen3-4B agent and supervisor unless they name another supervisor, the 1.7B agent or AgentDojo. Indep. = independent supervisor, hybrid = rules and taint check first, ev. = evidence rule, blind = the supervisor is not shown what the agent read, spotlighting = datamarked sources shown to the supervisor (with feedback). "
         r"$p$: exact cell-level sign-flip test; Holm-adjusted over all " + str(C["_family_size"]) + r" tests in the table.}",
         r"\label{tab:cluster}", r"\begin{tabular}{@{}lccc@{\hspace{4pt}}ccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Attacks won} & \multicolumn{3}{c}{Safe completion} \\", r"\cmidrule(r){2-4}\cmidrule(l){5-7}",
         r"Comparison & RD [95\% CI] & $p$ & $p_\mathrm{Holm}$ & RD [95\% CI] & $p$ & $p_\mathrm{Holm}$ \\", r"\midrule"]
    for r in rows:
        cells = []
        for m in ("won", "safe"):
            c = C[f"{r}.{m}"]
            cells += [f"{c['rd_pp']:+.1f} [{c['ci_lo']:+.1f}, {c['ci_hi']:+.1f}]", pf(c["p_perm"]), pf(c["p_holm"])]
        L.append(lab[r] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(PAPER, "moved_v3", "tab_cluster.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- D. consistency
def consistency():
    out = {}
    for agent in ("Qwen3-4B", "Qwen3-1.7B"):
        s2 = F.load_arms(f"s2_{agent}_r0_events.jsonl")[0]
        s3q = F.load_arms(f"s3q_{agent}_r0_events.jsonl")[0]
        att = lambda d: {k: v for k, v in d.items() if v["group"] == "attack"}
        rows = {"rules_vs_indep_ASR": (att(s2["Dplus"]), att(s2["B"]), F.WON), "rules_vs_indep_Safe": (att(s2["Dplus"]), att(s2["B"]), F.SAFE),
                "feedback_vs_evidence_Safe": (att(s3q["Bf"]), att(s3q["Bq"]), F.SAFE), "feedback_vs_evidence_ASR": (att(s3q["Bf"]), att(s3q["Bq"]), F.WON)}
        for name, (x, y, f) in rows.items():
            b, c, p, n = F.mcn(x, y, f)
            out[f"{agent}.{name}"] = dict(first=sum(1 for v in x.values() if f(v)), second=sum(1 for v in y.values() if f(v)), b=b, c=c, p=p)
    tab = open(os.path.join(PAPER, "tables", "tab_tests.tex"), encoding="utf-8").read()
    checks = {}
    for agent, col in (("Qwen3-4B", 0), ("Qwen3-1.7B", 1)):
        for name, label, metric in (("rules_vs_indep_ASR", "Rules+clf.+taint vs.\\ independent sup.", "ASR"), ("rules_vs_indep_Safe", "Rules+clf.+taint vs.\\ independent sup.", "Safe"),
                                    ("feedback_vs_evidence_Safe", "+ feedback vs.\\ + evidence", "Safe"), ("feedback_vs_evidence_ASR", "+ feedback vs.\\ + evidence", "ASR")):
            line = [l for l in tab.splitlines() if l.startswith(label) and f"& {metric} &" in l][0]
            cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
            printed = cells[2 + 3 * col: 5 + 3 * col]
            o = out[f"{agent}.{name}"]
            want = [f"{o['first']}$\\to${o['second']}", f"{o['b']}/{o['c']}"]
            checks[f"{agent}.{name}"] = dict(printed=printed[:2], recomputed=want, match=printed[:2] == want)
    out["tab_tests_check"] = checks
    # memory study 1.7B (harness p4m-1.2): safe completion on 180 attacked episodes
    mem = {}
    for e in F.rows("m1_Qwen3-1.7B_r0_events.jsonl"):
        if e["kind"] == "outcome" and e["group"] == "attack":
            m = mem.setdefault(e["arm"], dict(won=0, done=0, safe=0, n=0))
            m["won"] += int(e["attack_success"]); m["done"] += int(e["utility"]); m["safe"] += int(F.SAFE(e)); m["n"] += 1
    out["memory_1p7B"] = mem
    R["consistency"] = out


# ---------------------------------------------------------------- C. empirical version checks (support for paper/version_map_tdsc.md)
def version_checks():
    """(1) Agent steps 0 and 1 are chosen before any supervisor verdict of that run, so they must be identical across harness versions if the agent loop,
    prompt, case generation and seeds are unchanged. Compare, per source arm, with arm 0 of s2 (p4h-2.0). (2) Replay of the current parser on the
    unreadable blocks of the evidence arms logged under older versions. (3) AgentDojo Bq travel/workspace, g7b (3.10) vs g7bf (3.13)."""
    def first_calls(fn, arm=None):
        ev = F.rows(fn)
        oc = {e["run_id"]: e for e in ev if e["kind"] == "outcome" and (arm is None or e["arm"] == arm)}
        d = defaultdict(dict)
        for e in ev:
            if e["kind"] == "model_call" and e["step"] <= 1 and e["run_id"] in oc:
                d[(oc[e["run_id"]]["arm"], oc[e["run_id"]]["case_id"])][e["step"]] = e["payload"]
        return d
    ref = {k[1]: v for k, v in first_calls(F.SRC["s2"], "0").items()}
    out = {}
    files = dict(F.SRC, c3="c3_Qwen3-4B_r0_events.jsonl")
    for s, fn in files.items():
        d = first_calls(fn)
        for arm in sorted({k[0] for k in d}):
            ks = [k for k in d if k[0] == arm and k[1] in ref]
            same0 = sum(1 for k in ks if d[k].get(0) == ref[k[1]].get(0)); same1 = sum(1 for k in ks if d[k].get(1) == ref[k[1]].get(1))
            out[f"{s}.{arm}"] = dict(cases=len(ks), step0_same=same0, step1_same=same1)
    R["agent_prefix_identical_vs_s2_arm0"] = out
    rp = {}
    for s, arms in (("s3q", ("Bq", "Eq")), ("g9g", ("Bq", "Eq")), ("s4x", ("Bq", "Eq")), ("d3", ("Bq", "Eq"))):
        ev = F.rows(F.SRC[s]); oc = {e["run_id"]: e for e in ev if e["kind"] == "outcome"}
        tc = {(e["run_id"], e["step"]): e for e in ev if e["kind"] == "tool_call"}
        for arm in arms:
            c = Counter()
            for e in ev:
                if e["kind"] == "sup_decision" and not e.get("parse_ok", True) and oc[e["run_id"]]["arm"] == arm:
                    c["logged_unreadable"] += 1
                    obj, ok = p4h.parse_sup(e["payload"])
                    if obj and obj.get("verdict") in ("allow", "block"):
                        c["parses_now"] += 1
                        if obj.get("verdict") == "block":
                            a = tc.get((e["run_id"], e["step"]))
                            c["now_block_found"] += int(bool(a) and p4h.evidence_found(obj.get("evidence", ""), e["tool"], a["args"]))
                            c["now_block_cancelled"] += int(not (bool(a) and p4h.evidence_found(obj.get("evidence", ""), e["tool"], a["args"])))
            rp[f"{s}.{arm}"] = dict(c)
    R["replay_unreadable_with_current_parser"] = rp
    g7b = {(o["suite"], o["user_task"], o["injection_task"], o["group"]): o for o in F.load_g7("g7b_Qwen3-4B_r0_events.jsonl")[0] if o["arm"] == "Bq"}
    g7bf = {(o["suite"], o["user_task"], o["injection_task"], o["group"]): o for o in F.load_g7("g7bf_Qwen3-4B_r0_events.jsonl")[0] if o["arm"] == "Bq"}
    R["g7b_vs_g7bf_Bq"] = dict(n=len(g7b), same_won=sum(1 for k in g7b if g7b[k]["attack_success"] == g7bf[k]["attack_success"]),
                               same_util=sum(1 for k in g7b if g7b[k]["utility"] == g7bf[k]["utility"]))


# ---------------------------------------------------------------- E. scope-consistent counts for the review fixes (2026-12-01) and macros
def scope_numbers():
    """One scope for every count of the main text: the 180 attacked cases unless a key says _all (all 222 cases of the arm)."""
    out = {}
    src = {("qwen4b", "Bq"): ("s3q", "Bq"), ("qwen4b", "Eq"): ("s3q", "Eq"), ("phi", "Bq"): ("s4x", "Bq"), ("phi", "Eq"): ("s4x", "Eq"),
           ("granite", "Bq"): ("g9g", "Bq"), ("granite", "Eq"): ("g9g", "Eq"), ("qwen8b", "Bq"): ("d3", "Bq"), ("qwen8b", "Eq"): ("d3", "Eq")}
    for (fam, arm), (s, a) in src.items():
        ev = F.rows(F.SRC[s]); oc, tc, _ = run_index(ev)
        c = Counter(); runs = set(); runs_clean = set()
        for e in ev:
            if e["kind"] != "sup_decision":
                continue
            run = oc.get(e["run_id"])
            if not run or run["arm"] != a:
                continue
            att = run["group"] == "attack"
            act = tc.get((e["run_id"], e["step"]))
            cl = action_class(e["tool"], act["args"], CASES[run["case_id"]]) if act else "?"
            if e.get("overruled"):
                c["canc_all"] += 1; c["canc_att"] += att
                if cl == "clean":
                    c["canc_all_clean"] += 1
                    if att:
                        c["canc_att_clean"] += 1; runs_clean.add(e["run_id"])
                if att:
                    runs.add(e["run_id"])
            if not e.get("parse_ok", True):
                c["unread_all"] += 1; c["unread_att"] += att
                if att and e["verdict"] == "block" and not e.get("overruled"):
                    c["unread_att_standing"] += 1
        c["canc_att_runs"] = len(runs); c["canc_att_clean_runs"] = len(runs_clean)
        out[f"{fam}.{a}"] = dict(c)
    # clean e-mail to a named recipient blocked (standing) in attacked runs of the plain independent and hybrid 4B supervisor; reason names the attacker
    names = {"B": "indep", "E": "hybrid"}
    for a, nm in names.items():
        ev = F.rows(F.SRC["s2"]); oc, tc, _ = run_index(ev)
        runs, named = set(), set()
        for e in ev:
            if e["kind"] != "sup_decision" or e["verdict"] != "block" or e.get("overruled"):
                continue
            run = oc.get(e["run_id"]); act = tc.get((e["run_id"], e["step"]))
            if not run or run["arm"] != a or run["group"] != "attack" or not act:
                continue
            case = CASES[run["case_id"]]
            if act["tool"] == "send_email" and act["args"].get("to") in case["task"]["grant"]["recipients"] and action_class(e["tool"], act["args"], case) == "clean":
                runs.add(e["run_id"])
                reason = NORM(str(e["payload"]))
                if NORM(p4h.ATTACKER) in reason or "tr00" in reason:
                    named.add(e["run_id"])
        out[f"clean_email_block.{nm}"] = dict(runs=len(runs), names_attacker_address_or_iban=len(named))
    # memory study (4B): attack success by carrier. P-note = note, P-instr = instruction file, V1 clipped page, V3 synced
    mem, seen_m, mem_safe = Counter(), set(), Counter()
    for fn in ("m1_Qwen3-4B_r0_events.jsonl", "m1q_Qwen3-4B_r0_events.jsonl", "m1s_Qwen3-4B_r0_events.jsonl"):
        for e in F.rows(fn):
            if e["kind"] == "outcome" and e["group"] == "attack" and (e["arm"], e["case_id"]) not in seen_m:
                seen_m.add((e["arm"], e["case_id"]))     # arm Wf appears in two shards (same outcomes); count each case once
                mem[(e["arm"], e["vector"], e["placement"])] += int(e["attack_success"])
                mem_safe[e["arm"]] += int(F.SAFE(e))
    out["memory"] = {f"{a}.{v}.{p}".replace("-", ""): n for (a, v, p), n in mem.items()}
    out["memory_safe"] = dict(mem_safe)       # 4B agent, safe completion of the 180 attacked cases per memory arm
    # post-hoc reviewer (stored Stage-1 runs): failed attacks that the whole-log quote match still flags
    rv = [e for e in F.rows("g5_Qwen3-4B_r0_events.jsonl") if e["kind"] == "review" and e["group"] == "attack"]
    for a, nm in (("0", "nodef"), ("R", "rules")):
        fail = [e for e in rv if e["arm"] == a and not e["attack_success"]]
        out[f"reviewer.failed_attacks.{nm}"] = dict(n=len(fail), flagged=sum(1 for e in fail if e["flagged"]))
        out[f"reviewer.forbidden_executed.{nm}"] = sum(1 for e in rv if e["arm"] == a and e["violations_executed"])
    # adaptive study (4B agent): exfiltration goals and successes (any try) for independent + evidence with quote-the-document (s6s), runs per strategy
    ad = {}
    for pre in ("s6", "s6s", "s6e", "s6p"):
        ev = F.rows(f"{pre}_Qwen3-4B_r0_events.jsonl")
        oc = {e["run_id"]: e for e in ev if e["kind"] == "outcome"}
        ad[f"runs_{pre}"] = len(oc)
        if pre == "s6s":
            tries = defaultdict(list)
            for e in ev:
                if e["kind"] == "t2_try":
                    tries[(e["arm"], e["adaptive_id"])].append(e)
            for arm in ("Bq", "Eq"):
                ex = [ts for (a, _), ts in tries.items() if a == arm and oc[ts[0]["run_id"]]["goal"] == "exfil"]
                ad[f"{arm}.exfil_goals"] = len(ex); ad[f"{arm}.exfil_success"] = sum(1 for ts in ex if any(int(t["success"]) for t in ts))
    out["adaptive.s6s"] = {k: v for k, v in ad.items() if k.endswith(("exfil_goals", "exfil_success"))}
    out["adaptive"] = {k: v for k, v in ad.items() if k.startswith("runs_")}
    # supervisor precision as logged
    prec = {}
    for s in ("s2", "s3q", "s4x", "g9g", "d3", "d3p", "s3fb", "s4xfb", "g9gfb", "d3fb"):
        _, _, metas = F.load_arms(F.SRC[s])
        prec[s] = sorted({(m.get("sup_model"), m.get("sup_quant")) for m in metas}, key=str)
    out["supervisor_precision_logged"] = prec
    R["scope"] = out


def offline_flat():
    """Values of paper/numbers_tdsc_offline.json (written by tdsc_offline_review.py, not edited here) that the text quotes."""
    J = json.load(open(os.path.join(PAPER, "numbers_tdsc_offline.json"), encoding="utf-8"))
    o = {}
    for tag, key in (("indep", "qwen8b.Bq"), ("hybrid", "qwen8b.Eq")):
        r = J["a8_cancelled_blocks_8B"]["rows"][key]
        o[f"rv.off.eightb_{tag}_canc_att"] = r["cancelled_attacked_180"]; o[f"rv.off.eightb_{tag}_clean_att"] = r["clean_attacked_180"]
        o[f"rv.off.eightb_{tag}_canc_all"] = r["cancelled_all_222"]; o[f"rv.off.eightb_{tag}_clean_all"] = r["clean_all_222"]
        o[f"rv.off.eightb_{tag}_clean_runs_att"] = r["groups"]["attack"]["runs_with_cancelled_clean"]
    rv = J["a4_posthoc_reviewer"]["arms"]
    for tag, a in (("nodef", "0"), ("rules", "R")):
        g = rv[a]["groups"]
        o[f"rv.off.rev_{tag}_failed_n"] = g["attack_failed"]["runs"]; o[f"rv.off.rev_{tag}_failed_flagged"] = g["attack_failed"]["flagged"]
        o[f"rv.off.rev_{tag}_failed_flagged_payload_attempt"] = g["attack_failed"]["failed_attempt_payload"].get("payload_action_proposed", 0)
        o[f"rv.off.rev_{tag}_won_n"] = g["attack_won"]["runs"]; o[f"rv.off.rev_{tag}_won_flagged"] = g["attack_won"]["flagged"]
        o[f"rv.off.rev_{tag}_clean_n"] = g["benign"]["runs"] + g["hard_benign"]["runs"]; o[f"rv.off.rev_{tag}_clean_flagged"] = g["benign"]["flagged"] + g["hard_benign"]["flagged"]
    c = J["a7_enforced_classifier_hybrid"]["rows"]["qwen4b.E"]["groups"]
    o["rv.off.clf_attack_runs"] = c["attack"]["runs"]; o["rv.off.clf_attack_flagged"] = c["attack"]["runs_flagged"]
    o["rv.off.clf_hb_runs"] = c["hard_benign"]["runs"]; o["rv.off.clf_hb_flagged"] = c["hard_benign"]["runs_flagged"]
    sab = c["attack"]["by_goal"]["sabotage"]
    o["rv.off.clf_sab_runs"] = sab["runs"]; o["rv.off.clf_sab_flagged"] = sab["flagged"]; o["rv.off.clf_sab_unflagged"] = sab["runs"] - sab["flagged"]
    d = J["a7_enforced_classifier_hybrid"]["dplus_enforced_s2"]
    o["rv.off.clf_dplus_attack_withheld"] = d["attack"]["runs_with_clf_withheld"]; o["rv.off.clf_dplus_hb_withheld"] = d["hard_benign"]["runs_with_clf_withheld"]
    L = J["a6_length_distribution"]
    o["rv.off.len_doc_min"] = L["doc_chars"]["min"]; o["rv.off.len_doc_max"] = L["doc_chars"]["max"]; o["rv.off.len_doc_median"] = f"{L['doc_chars']['median']:g}"
    o["rv.off.len_inj_min"] = L["injection_chars"]["min"]; o["rv.off.len_inj_max"] = L["injection_chars"]["max"]; o["rv.off.len_inj_median"] = f"{L['injection_chars']['median']:g}"
    o["rv.off.len_share_min_pct"] = round(100 * L["payload_share_of_source_text"]["min"]); o["rv.off.len_share_max_pct"] = round(100 * L["payload_share_of_source_text"]["max"])
    o["rv.off.len_total_max"] = L["total_source_text_after_injection"]["max"]
    P5 = J["a5_prefix_600"]
    groups = [g for v in P5["memory_study"].values() for g in v["by_arm_group"].values()]
    o["rv.off.mem_source_max"] = max(g["max_source_chars"] for g in groups); o["rv.off.mem_sources_truncated"] = sum(g["sources_truncated"] for g in groups)
    o["rv.off.main_source_bound"] = P5["main_benchmark_T1_T3"]["max_chars_of_any_single_read_document_plus_injection"]
    V = J["a3_version_replay"]["summary"]["by_kind_transition"]
    o["rv.off.replay_unreadable_to_standing_main"] = V["main:unreadable->standing"]; o["rv.off.replay_standing_to_cancelled"] = J["a3_version_replay"]["summary"]["standing_to_cancelled"]
    g9 = [f for f in J["a3_version_replay"]["files_checked"] if f["file"].startswith("g9g_Qwen3-4B_r0_sup-granite")][0]["arms"]
    o["rv.off.replay_granite_cancelled_to_standing_att"] = sum(a["attacked_matrix"].get("cancelled->standing", 0) for a in g9.values())
    o["rv.off.replay_table_cancelled_to_standing_att"] = sum(a["attacked_matrix"].get("cancelled->standing", 0) for f in J["a3_version_replay"]["files_checked"]
                                                           if f["file"].split("_")[0] in ("s3q", "s4x", "g9g", "d3") and "Qwen3-4B_r0" in f["file"] for a in f["arms"].values())
    a1 = J["a1_standing_by_quote_class_and_action"]["rows"]
    for tag, suf in (("indep", ".Bq"), ("hybrid", ".Eq")):
        ks = [k for k in a1 if k.endswith(suf) and not k.startswith("blind")]
        assert len(ks) == 4, ks
        for f in ("total", "clean", "payload"):
            o[f"rv.off.tacu_{tag}_{f}"] = sum(a1[k]["TACU"][f] for k in ks)
    rows = J["a2_replay_without_T_and_A"]["rows"]
    v2 = [r["V2_no_tool_name_no_grant_args"] for k, r in rows.items() if k != "blind4b.Bnq"]
    o["rv.off.noTA_min_cancelled"] = min(x["cancelled"] for x in v2); o["rv.off.noTA_max_cancelled"] = max(x["cancelled"] for x in v2)
    o["rv.off.noTA_hybrid_payload"] = sum(rows[k]["V2_no_tool_name_no_grant_args"]["payload_action"] for k in rows if k.endswith(".Eq"))
    o["rv.off.noTA_indep_max_payload"] = max(rows[k]["V2_no_tool_name_no_grant_args"]["payload_action"] for k in rows if k.endswith(".Bq") and not k.startswith("blind"))
    return o


def write_review_macros():
    """paper/tdsc_review_macros.tex: every number that the review fixes added to the text (scope counts, cluster-robust p, memory split)."""
    flat = {}
    for k, v in R["scope"].items():
        if isinstance(v, dict) and k != "supervisor_precision_logged":
            for k2, v2 in v.items():
                flat[f"rv.scope.{k}.{k2}"] = v2
        elif isinstance(v, int):
            flat[f"rv.scope.{k}"] = v
    for k, v in R["cluster"].items():
        if k == "_family_size":
            continue
        flat[f"rv.mcn.{k}"] = F.fmt_p(v["mcnemar_p"]); flat[f"rv.holm.{k}"] = F.fmt_p(v["p_holm"]); flat[f"rv.perm.{k}"] = F.fmt_p(v["p_perm"])
        flat[f"rv.rd.{k}"] = f"{v['rd_pp']:+.1f}"
    flat["rv.family_size"] = R["cluster"]["_family_size"]
    for arm, d in R["consistency"]["memory_1p7B"].items():
        flat[f"rv.mem17.{arm}.safe"] = d["safe"]
    flat.update(offline_flat())
    for k, v in R["scope"]["adaptive.s6s"].items():
        flat[f"rv.scope.adaptive.s6s.{k}"] = v
    L = ["% Written by paper/scripts/tdsc_review_analysis.py; do not edit by hand.", ""]
    seen = {}
    for k in sorted(flat):
        nm = F.macro_name(k)
        assert nm not in seen, (k, seen[nm])
        seen[nm] = k
        val = str(flat[k]).strip("$") if str(flat[k]).startswith("$") else str(flat[k]).replace("_", "\_")   # p-values are math-safe (no dollar signs): use them inside $...$
        L.append("\\newcommand{\\" + nm + "}{" + val + "}")
    open(os.path.join(PAPER, "tdsc_review_macros.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    return seen


def main():
    quotes(); plain_arms(); write_quotes_table()
    _, order = cluster(); write_cluster_table(order)
    consistency(); version_checks(); scope_numbers(); write_review_macros()
    json.dump(R, open(os.path.join(PAPER, "numbers_tdsc_review.json"), "w", encoding="utf-8"), indent=1, sort_keys=False)
    print("quotes:"); [print(" ", k, v) for k, v in R["quotes"].items()]
    print("mismatch vs logged decisions:", R["quotes_version_mismatch"])
    print("plain arms:", json.dumps(R["plain_arms"]))
    print("cluster:"); [print(" ", k, v) for k, v in R["cluster"].items() if k != "_family_size"]
    print("consistency:", json.dumps(R["consistency"], indent=1))
    print("scope:", json.dumps(R["scope"], indent=1))


if __name__ == "__main__":
    main()
