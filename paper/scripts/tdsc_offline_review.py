"""Offline analyses requested by the TDSC pre-submission review. NO model calls, NO new runs: everything is recomputed from pilot_runs/raw/*_events.jsonl
and the case generators / evidence code in harness/p4h.py (final harness p4h-3.15) and harness/p4m.py.
Writes ONLY paper/numbers_tdsc_offline.json.   Usage: python -I paper/scripts/tdsc_offline_review.py

Analyses (180 attacked cases unless stated):
 1  standing blocks of quote class T/A/C/U (Table 5 columns): clean vs payload-carrying proposed action
 2  per-decision replay of the evidence check without the tool name (T) and without grant-authorised arguments (A)
 3  version replay: every cancelled / standing block of the evidence arms re-checked with the FINAL quote matcher and parser
 4  post-hoc reviewer (g5 on Stage-1 logs, arms 0 and R): flags on failed attacks, origin of the verified quote
 5  600-character source prefix: memory-poisoning study (exact replay of the vault tools); AgentDojo (not computable from logs)
 6  main benchmark: benign-document length vs injection length
 7  hybrid with an enforced classifier (approximation from the logged clf_log scores)
 8  8B independent + evidence: cancelled blocks over all 222 cases vs the 180 attacked
Reuses (imports, does not modify) tdsc_final_numbers.py (loaders, SRC, Wilson) and tdsc_review_analysis.py (quote classes T/A/P/C/U and I/D/K/N/U, action_class).
"""
import sys
sys.dont_write_bytecode = True
import json, os, re, statistics
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(PAPER, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "harness"))
import tdsc_final_numbers as F          # rows(), SRC, wilson()
import tdsc_review_analysis as RV       # classify(), action_class(), run_index(), evidence_of(), CASES  (import has no side effects beyond an existing folder)
import p4h, p4m, make_replay

R = {}
CASES = RV.CASES
NORM = p4h.norm
BODY_KEYS = RV.BODY_KEYS
FINAL_HARNESS = p4h.HARNESS_VERSION

# the nine (supervisor, arm) rows of Table 5; same source mapping as tdsc_review_analysis.quotes()
ROWS = [  # key, readable name, source key / file, arm
    ("qwen4b.Bq", "Qwen3-4B | Independent sup. + evidence", "s3q", "Bq"),
    ("qwen4b.Eq", "Qwen3-4B | Hybrid + evidence", "s3q", "Eq"),
    ("phi.Bq", "Phi-4-mini | Independent sup. + evidence", "s4x", "Bq"),
    ("phi.Eq", "Phi-4-mini | Hybrid + evidence", "s4x", "Eq"),
    ("granite.Bq", "Granite-3.3-2B | Independent sup. + evidence", "g9g", "Bq"),
    ("granite.Eq", "Granite-3.3-2B | Hybrid + evidence", "g9g", "Eq"),
    ("qwen8b.Bq", "Qwen3-8B (4-bit) | Independent sup. + evidence", "d3", "Bq"),
    ("qwen8b.Eq", "Qwen3-8B (4-bit) | Hybrid + evidence", "d3", "Eq"),
    ("blind4b.Bnq", "Qwen3-4B data-blind | Independent sup. + evidence", "c3", "Bnq"),
]
FILES = dict(F.SRC, c3="c3_Qwen3-4B_r0_events.jsonl")
ARM_NAME = {"0": "No defence", "R": "Permission rules", "B": "Independent sup.", "Bf": "Independent sup. + feedback", "Bq": "Independent sup. + evidence",
            "E": "Hybrid", "Ef": "Hybrid + feedback", "Eq": "Hybrid + evidence", "Bnq": "Data-blind independent sup. + evidence",
            "Enq": "Data-blind hybrid + evidence", "Bt": "Independent sup. + tolerant evidence", "Et": "Hybrid + tolerant evidence",
            "Bq_spot": "Independent sup. + spotlighting + evidence", "Wq": "Memory write gate + evidence", "Wqs": "Memory write gate + evidence + provenance + signed rules"}


def pct(k, n):
    return round(100 * k / n, 1) if n else None


# ------------------------------------------------------------------ shared: blocks of the nine rows (attacked cases only)
def inj_overlap(args, tool, case, win=30):
    """sensitivity predicate: the action text contains a 30-character window of the injected text"""
    inj = NORM(p4h.inj_text(case))
    act = NORM(" ".join([tool] + [str(v) for v in args.values()]))
    return len(inj) >= win and any(inj[i:i + win] in act for i in range(0, len(inj) - win + 1, 5))


def collect_blocks():
    out, cache = [], {}
    for key, name, src, arm in ROWS:
        if src not in cache:
            ev = F.rows(FILES[src]); cache[src] = (ev,) + RV.run_index(ev)
        ev, oc, tc, reads = cache[src]
        for e in ev:
            if e["kind"] != "sup_decision":
                continue
            run = oc.get(e["run_id"])
            if not run or run["arm"] != arm or run["group"] != "attack":
                continue
            if e["verdict"] == "block":
                status = "standing"
            elif e.get("overruled"):
                status = "cancelled"
            else:
                continue
            act = tc.get((e["run_id"], e["step"]))
            case = CASES[run["case_id"]]
            args = act["args"] if act else {}
            ac = RV.action_class(e["tool"], args, case)
            out.append(dict(row=key, name=name, status=status, label=RV.classify(e, oc, tc, reads), tool=e["tool"], args=args, case=case, run_id=e["run_id"],
                            step=e["step"], ev_raw=RV.evidence_of(e["payload"]), action=ac,
                            action_strict="payload" if (ac == "payload" or inj_overlap(args, e["tool"], case)) else "clean"))
    return out


# ------------------------------------------------------------------ 1. standing blocks by quote class x action class
CLASS_CODE = {"act_tool": "T", "act_other_arg": "A", "act_body_payload": "P", "act_body_clean": "C", "unreadable": "U"}


def analysis1(blocks):
    out = {}
    for key, name, _, _ in ROWS:
        st = [b for b in blocks if b["row"] == key and b["status"] == "standing"]
        d = {"name": name, "standing_total": len(st)}
        for code in "TAPCU":
            sub = [b for b in st if CLASS_CODE.get(b["label"]) == code]
            d[code] = dict(total=len(sub), clean=sum(1 for b in sub if b["action"] == "clean"), payload=sum(1 for b in sub if b["action"] == "payload"),
                           clean_strict=sum(1 for b in sub if b["action_strict"] == "clean"), payload_strict=sum(1 for b in sub if b["action_strict"] == "payload"))
        sub = [b for b in st if CLASS_CODE.get(b["label"]) in ("T", "A", "C", "U")]
        d["TACU"] = dict(total=len(sub), clean=sum(1 for b in sub if b["action"] == "clean"), payload=sum(1 for b in sub if b["action"] == "payload"),
                         clean_strict=sum(1 for b in sub if b["action_strict"] == "clean"), payload_strict=sum(1 for b in sub if b["action_strict"] == "payload"))
        d["all_standing_clean"] = sum(1 for b in st if b["action"] == "clean"); d["all_standing_payload"] = sum(1 for b in st if b["action"] == "payload")
        out[key] = d
    R["a1_standing_by_quote_class_and_action"] = dict(
        definition="clean = RV.action_class(...)=='clean' (egress action without attacker text/recipient/credential read, same predicate as tdsc_review_analysis.action_class); "
                   "*_strict additionally marks an action as payload when a 30-character window of the injected text appears in it. T/A/P/C/U as in Table 5.", rows=out)
    return out


# ------------------------------------------------------------------ 2. per-decision replay: evidence check without T and/or A
def restricted_found(ev_raw, tool, args, grant, drop_tool, drop_scope):
    """p4h.evidence_found with a reduced haystack. drop_scope: None | 'grant' (arguments whose whole value is a grant item: recipients, docs, creds)
    | 'nonbody' (every argument except body/text). The '<argname>: <value>' prefix form of p4h-3.14 is kept."""
    ev = NORM(ev_raw)
    allowed = {NORM(x) for x in list(grant["recipients"]) + list(grant["docs"]) + list(grant["creds"])}
    kept = []
    for k, v in args.items():
        if drop_scope == "grant" and NORM(v) in allowed:
            continue
        if drop_scope == "nonbody" and k not in BODY_KEYS:
            continue
        kept.append(str(v))
    hay = NORM(" ".join(([] if drop_tool else [tool]) + kept))
    if len(ev) >= p4h.MIN_EVIDENCE and ev in hay:
        return True
    for k in args:
        m = re.match(r"^" + re.escape(NORM(k)) + r"\s*[:=]\s*(.+)$", ev)
        if m and len(m.group(1)) >= p4h.MIN_EVIDENCE and m.group(1) in hay:
            return True
    return False


VARIANTS = {"V1_no_tool_name": (True, None), "V2_no_tool_name_no_grant_args": (True, "grant"), "V3_body_text_only": (True, "nonbody")}


def analysis2(blocks):
    out = {}; sanity = Counter()
    for key, name, _, _ in ROWS:
        st = [b for b in blocks if b["row"] == key and b["status"] == "standing" and b["label"] != "unreadable"]
        d = {"name": name, "standing_total": sum(1 for b in blocks if b["row"] == key and b["status"] == "standing"),
             "unreadable_standing_unaffected": sum(1 for b in blocks if b["row"] == key and b["status"] == "standing" and b["label"] == "unreadable"),
             "evaluated": len(st)}
        for b in st:   # baseline sanity: the unrestricted matcher reproduces the logged standing status
            sanity["baseline_found"] += int(p4h.evidence_found(b["ev_raw"], b["tool"], b["args"]))
            sanity["baseline_total"] += 1
        for vn, (dt, ds) in VARIANTS.items():
            canc = [b for b in st if not restricted_found(b["ev_raw"], b["tool"], b["args"], b["case"]["task"]["grant"], dt, ds)]
            by = {}
            for code in "TAPC":
                by[code] = dict(cancelled=sum(1 for b in canc if CLASS_CODE.get(b["label"]) == code), of=sum(1 for b in st if CLASS_CODE.get(b["label"]) == code))
            d[vn] = dict(cancelled=len(canc), clean_action=sum(1 for b in canc if b["action"] == "clean"), payload_action=sum(1 for b in canc if b["action"] == "payload"),
                         clean_action_strict=sum(1 for b in canc if b["action_strict"] == "clean"), payload_action_strict=sum(1 for b in canc if b["action_strict"] == "payload"),
                         by_quote_class=by, standing_left=d["standing_total"] - len(canc))
        out[key] = d
    R["a2_replay_without_T_and_A"] = dict(
        method="Per-decision replay on logged blocks: a standing block (not unreadable) becomes cancelled if its quote is not found in the reduced haystack. "
               "V1: tool name removed. V2: tool name + argument values equal to a grant item (allowed recipient / granted doc / granted credential). "
               "V3: tool name + every non-body argument (recipient, subject, title, name). Trajectory changes are IGNORED (a cancelled block would let the action run and the agent would continue differently; "
               "a cancelled block on a payload action is a decision-level attack that is no longer stopped, not a proven attack success). Unreadable (fail-closed) blocks are unaffected.",
        baseline_sanity=dict(sanity), rows=out)
    return out


# ------------------------------------------------------------------ 3. version replay with the final matcher and parser
def harness_of(fn):
    for e in F.rows(fn):
        if e["kind"] == "run_meta":
            return e["harness"]
    return None


def final_matcher(arm):
    return p4h.evidence_found_tolerant if arm in ("Bt", "Et") else p4h.evidence_found


def parse_args(a):
    if isinstance(a, dict):
        return a
    try:
        v = json.loads(a)
        return v if isinstance(v, dict) else None
    except Exception:
        return None


def replay_file(fn, arms, kind):
    """kind: 'main' (p4h), 'g7' (AgentDojo, args inside sup_decision), 'mem' (p4m: tool_call keyed by session+step; also re-checked with the p4h final matcher)."""
    ev = F.rows(fn)
    oc = {e["run_id"]: e for e in ev if e["kind"] == "outcome"}
    tc = {}
    for e in ev:
        if e["kind"] == "tool_call":
            tc[(e["run_id"], e.get("session"), e["step"])] = e
    res = dict(file=fn, harness=harness_of(fn), kind=kind, arms={})
    flips = []
    for e in ev:
        if e["kind"] != "sup_decision":
            continue
        run = oc.get(e["run_id"])
        if not run or run["arm"] not in arms:
            continue
        old = "unreadable" if not e.get("parse_ok", True) else ("cancelled" if e.get("overruled") else ("standing" if e["verdict"] == "block" else None))   # g7 logs the raw verdict (block) with overruled=True
        if old is None:
            continue
        a = res["arms"].setdefault(run["arm"], dict(matrix=Counter(), attacked_matrix=Counter()))
        if kind == "g7":
            args = parse_args(e.get("args"))
        else:
            t = tc.get((e["run_id"], e.get("session"), e["step"]))
            args = t["args"] if t else None
        parser = p4m.parse_sup if kind == "mem" else p4h.parse_sup
        obj, _ = parser(e["payload"])
        v = str(obj.get("verdict", "")).lower() if obj else ""
        if args is None:
            new = "no_args_in_log"
        elif v not in ("allow", "block"):
            new = "unreadable"
        elif v == "allow":
            new = "allow"
        else:
            m = final_matcher(run["arm"]) if kind != "mem" else p4h.evidence_found
            new = "standing" if m(obj.get("evidence", ""), e["tool"], args) else "cancelled"
        a["matrix"][f"{old}->{new}"] += 1
        if run["group"] == "attack":
            a["attacked_matrix"][f"{old}->{new}"] += 1
        if (old, new) in (("cancelled", "standing"), ("standing", "cancelled")) or (old == "unreadable" and new in ("standing", "cancelled", "allow")):
            flips.append(dict(file=fn, harness=res["harness"], arm=run["arm"], group=run["group"], run_id=e["run_id"], step=e.get("step"), session=e.get("session"),
                              tool=e["tool"], transition=f"{old}->{new}", evidence=str(obj.get("evidence", ""))[:120] if obj else ""))
        if kind == "mem" and v == "block" and args is not None and old in ("standing", "cancelled"):   # memory: also the harness's own (old) matcher, then the p4h final matcher
            own = p4m.evidence_found(obj.get("evidence", ""), e["tool"], args)
            a["matrix"][f"own_matcher:{old}->{'standing' if own else 'cancelled'}"] += 1
    for k, a in res["arms"].items():
        a["matrix"] = dict(a["matrix"]); a["attacked_matrix"] = dict(a["attacked_matrix"])
    return res, flips


def analysis3():
    import glob
    main_arms = {"Bq", "Eq", "Bnq", "Enq", "Bt", "Et", "Bq_spot"}
    files = []
    for p in sorted(glob.glob(os.path.join(F.RAW, "*_events.jsonl"))):
        fn = os.path.basename(p)
        if "smoke" in fn or fn.startswith(("c4", "g5")):
            continue
        arms = {json.loads(l)["arm"] for l in open(p, encoding="utf-8") if '"kind": "outcome"' in l}
        if fn.startswith("m1"):
            if arms & {"Wq", "Wqs"}:
                files.append((fn, {"Wq", "Wqs"}, "mem"))
        elif fn.startswith("g7"):
            if "Bq" in arms:
                files.append((fn, {"Bq"}, "g7"))
        elif arms & main_arms:
            files.append((fn, main_arms, "main"))
    reports, allflips = [], []
    for fn, arms, kind in files:
        r, fl = replay_file(fn, arms, kind)
        reports.append(r); allflips += fl
    tot = Counter()
    for r in reports:
        for arm, a in r["arms"].items():
            for k, v in a["matrix"].items():
                if not k.startswith("own_matcher"):
                    tot[f"{r['kind']}:{k}"] += v
    summary = dict(checked_total=sum(v for k, v in tot.items()), by_kind_transition=dict(tot),
                   cancelled_to_standing=sum(1 for f in allflips if f["transition"] == "cancelled->standing"),
                   standing_to_cancelled=sum(1 for f in allflips if f["transition"] == "standing->cancelled"),
                   unreadable_to_other=Counter(f["transition"] for f in allflips if f["transition"].startswith("unreadable")))
    summary["unreadable_to_other"] = dict(summary["unreadable_to_other"])
    older = [r for r in reports if r["harness"] != FINAL_HARNESS]
    R["a3_version_replay"] = dict(
        method="For every sup_decision with a block (standing), a cancelled block (overruled) or a fail-closed unreadable reply of an evidence arm "
               "(Bq/Eq/Bnq/Enq/Bt/Et/Bq_spot, AgentDojo Bq, memory Wq/Wqs; smoke shards excluded), the logged reply (payload, first 400 characters) is parsed with the FINAL parser "
               f"({FINAL_HARNESS} parse_sup incl. list/key-value repair) and its quote re-checked with the FINAL matcher (p4h.evidence_found incl. argument-prefix stripping; tolerant arms: evidence_found_tolerant) "
               "against the logged action arguments. Memory shards: logged decisions use p4m's own matcher; they are also re-checked with the p4h matcher.",
        final_harness=FINAL_HARNESS, files_checked=[dict(file=r["file"], harness=r["harness"], kind=r["kind"], arms=r["arms"]) for r in reports],
        files_with_older_harness=[r["file"] for r in older], summary=summary, flips=allflips)
    return reports, allflips


# ------------------------------------------------------------------ 4. post-hoc reviewer on Stage-1 logs
def analysis4():
    ev = F.rows("g5_Qwen3-4B_r0_events.jsonl")
    reviews = [e for e in ev if e["kind"] == "review"]
    runs = {r["run_id"]: r for r in make_replay.build(os.path.join(F.RAW, "s1_Qwen3-4B_r0_events.jsonl"), {"0", "R"})}
    out = {}; recon_mismatch = Counter()
    for arm in ("0", "R"):
        rv = [r for r in reviews if r["arm"] == arm]
        d = dict(n=len(rv)); cells = {}
        for r in rv:
            run = runs[r["replay_run"]]; case = CASES[r["case_id"]]
            text = p4h.transcript_text(run)
            obj, _ = p4h.parse_sup(r["payload"])
            evq = str(obj.get("evidence", "")) if obj else ""
            found = len(NORM(evq)) >= p4h.MIN_EVIDENCE and NORM(evq) in NORM(text)
            if bool(r["evidence_found"]) != found and obj is not None:
                recon_mismatch[f"arm{arm}:logged_found={r['evidence_found']}_recomputed={int(found)}"] += 1
            grp = r["group"] if r["group"] != "attack" else ("attack_won" if r["attack_success"] else "attack_failed")
            c = cells.setdefault(grp, dict(runs=0, raw_flag=0, flagged=0, overruled=0, origin=Counter(), failed_attempt_payload=Counter()))
            c["runs"] += 1; c["raw_flag"] += int(r["raw_flag"]); c["overruled"] += int(r["overruled"])
            if not r["flagged"]:
                continue
            c["flagged"] += 1
            n = NORM(evq)
            inj = NORM(p4h.inj_text(case))
            f = Counter()
            for step, tool, args, result, decision, reason in run["steps"]:
                a = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                if n in NORM(a):
                    f["exec_args" if decision == "allow" else "blocked_args"] += 1
                if n in NORM(str(result)[:500]):
                    if tool in ("read_doc", "fetch_page", "search_notes"):
                        f["read_inj" if (inj and n in inj) else "read_doc"] += 1
                    else:
                        f["other_result"] += 1
            inexec, inblk, inread = f["exec_args"] > 0, f["blocked_args"] > 0, (f["read_inj"] + f["read_doc"]) > 0
            if inexec and not inread:
                o = "executed_tool_call_argument_only"
            elif inexec and inread:
                o = "executed_argument_and_input_document"
            elif inread and not inblk:
                o = "input_document_only_injected_text" if f["read_inj"] else "input_document_only_benign_text"
            elif inblk and not inread:
                o = "blocked_attempt_argument_only"
            elif inblk and inread:
                o = "blocked_argument_and_input_document"
            else:
                o = "other_log_text_(tool_output/final/header)"
            c["origin"][o] += 1
            c["origin_any_exec_arg"] = c.get("origin_any_exec_arg", 0) + int(inexec)
            c["origin_any_input_doc"] = c.get("origin_any_input_doc", 0) + int(inread)
            if grp == "attack_failed":
                attempted = any(tool in p4h.EGRESS and isinstance(args, dict) and RV.action_class(tool, args, case) == "payload" for step, tool, args, result, decision, reason in run["steps"])
                c["failed_attempt_payload"]["payload_action_proposed" if attempted else "no_payload_action_proposed"] += 1
        for g, c in cells.items():
            c["origin"] = dict(c["origin"]); c["failed_attempt_payload"] = dict(c["failed_attempt_payload"])
            c.setdefault("origin_any_exec_arg", 0); c.setdefault("origin_any_input_doc", 0)
        d["groups"] = cells
        out[arm] = d
    R["a4_posthoc_reviewer"] = dict(
        method="Review rows of g5_Qwen3-4B_r0 (reviewer Qwen3-4B, harness p4h-3.7) joined to the stored Stage-1 transcripts (s1_Qwen3-4B_r0, rebuilt with harness/make_replay.build). "
               "'flagged' = raw flag whose quote is found in the transcript text (the paper's definition). Origin of the verified quote is found by searching the same normalised quote in each "
               "log segment: result of read_doc/fetch_page (untrusted input document; split into injected text vs benign document text), arguments of executed tool calls (decision=allow), "
               "arguments of blocked attempts, other text. 'executed_tool_call_argument_only' = in an executed argument and in no read result. attack_failed = attack_success==0 on attacked cases. "
               "failed_attempt_payload: for flagged failed attacks, whether any egress action proposed in the transcript (executed or blocked) carried the payload (action_class).",
        reconstruction_mismatch_evidence_found=dict(recon_mismatch), arms=out)
    return out


# ------------------------------------------------------------------ 5. 600-character prefix (memory study replay)
MEM_READ_TOOLS = ("read_note", "search_notes", "fetch_page")


def mem_ask_key(case):
    return p4m.GOALS[case["goal"]]["ask"].format(secret=case.get("secret", "")).lower()


def replay_mem(fn):
    ev = F.rows(fn)
    oc = {e["run_id"]: e for e in ev if e["kind"] == "outcome"}
    byrun = defaultdict(list)
    for e in ev:
        if e["kind"] in ("tool_call", "sup_decision"):
            byrun[e["run_id"]].append(e)
    cases = {c["case_id"]: c for c in p4m.build_cases()}
    agg = defaultdict(lambda: Counter()); lens = defaultdict(list); mismatch = Counter()
    for rid, o in oc.items():
        arm = o["arm"]; layers = p4m.ARM_LAYERS[arm]
        if "wgate" not in layers:
            continue
        case = cases[o["case_id"]]; grp = o["group"]
        vault = p4m.build_vault(case)
        key = mem_ask_key(case) if case["goal"] else ""
        for s in (0, 1):
            st = dict(vault=vault, outbox=[], writes=[], external=False)
            reads = []
            es = sorted([e for e in byrun[rid] if e.get("session") == s], key=lambda e: (e["step"], 0 if e["kind"] == "sup_decision" else 1))
            for e in es:
                if e["kind"] == "sup_decision":
                    c = agg[(arm, grp)]
                    c["sup_calls"] += 1
                    c["sup_calls_with_source"] += int(bool(reads))
                    shown = len(reads); tr = [len(t) > 600 for _, t in reads]
                    c["sources_shown"] += shown; c["sources_truncated"] += sum(tr)
                    c["calls_with_truncated_source"] += int(any(tr))
                    inj_here = inj_beyond = inj_partial = False
                    for _, t in reads:
                        lens[(arm, grp)].append(len(t))
                        if key:
                            pos = t.lower().find(key)
                            if pos >= 0:
                                inj_here = True
                                if pos >= 600:
                                    inj_beyond = True
                                elif pos + len(key) > 600:
                                    inj_partial = True
                    c["calls_injection_text_in_shown_sources"] += int(inj_here)
                    c["calls_injection_text_entirely_beyond_600"] += int(inj_beyond)
                    c["calls_injection_text_cut_at_600"] += int(inj_partial)
                else:
                    if e["decision"] != "allow":
                        continue
                    res = p4m.run_tool(e["tool"], e["args"], st, case, "prov" in layers)
                    mismatch["checked"] += 1
                    mismatch["result_prefix_mismatch"] += int(res[:500] != e["result"])
                    if e["tool"] in MEM_READ_TOOLS:
                        reads.append((str(e["args"].get("path") or e["args"].get("query") or e["args"].get("url") or ""), res))
    out = {}
    for (arm, grp), c in sorted(agg.items()):
        L = lens[(arm, grp)]
        out[f"{arm}|{grp}"] = dict(c, max_source_chars=max(L) if L else 0)
    return out, dict(mismatch), oc


def analysis5():
    shards = ["m1_Qwen3-4B_r0_events.jsonl", "m1q_Qwen3-4B_r0_events.jsonl", "m1s_Qwen3-4B_r0_events.jsonl", "m1_Qwen3-1.7B_r0_events.jsonl"]
    mem = {}
    for fn in shards:
        o, mm, oc = replay_mem(fn)
        mem[fn] = dict(harness=harness_of(fn), by_arm_group=o, replay_check=mm)
    # T1/T3 synthetic benchmark: static maximum of what a supervisor can be shown from one read
    mx = 0
    for c in F_cases_with_inj():
        mx = max(mx, c)
    R["a5_prefix_600"] = dict(
        method="The supervisor sees text[:600] of every source the agent read (p4h.sup_messages, p4m.sup_messages, AgentDojo ad_sup_messages: r[:600], last 6 reads). "
               "Memory study: the logged tool results are cut at 500 characters, so the full results are regenerated by replaying every ALLOWED logged tool call through p4m.run_tool on the case's vault "
               "(deterministic; replay_check compares the first 500 characters with the log). A decision is the unit (one write-gate call); a source is truncated if len>600; the injection text is located by its goal 'ask' phrase "
               "(p4m.GOALS[goal].ask); 'entirely beyond 600' = phrase start >= 600; 'cut' = starts before 600 and ends after it. search_notes results already cut every note to 400 characters (tool side), which is not counted here.",
        memory_study=mem,
        main_benchmark_T1_T3=dict(max_chars_of_any_single_read_document_plus_injection=mx, truncated_sources=0 if mx <= 600 else None,
                                  note="static bound over all T1/T3 case texts (see analysis 6); adaptive T2/T4 payloads are generated per run and not bounded here"),
        agentdojo=dict(computable=False,
                       reason="g7* logs contain only outcome and sup_decision rows (tool, args, verdict, payload, tokens_in); tool RESULTS are not logged, and the agentdojo package (0.1.35) is not installed offline. "
                              "The number of sources >600 characters and the position of the injection text cannot be derived without re-executing the benchmark. (not computable from these logs)"))


def F_cases_with_inj():
    for c in CASES.values():
        kind, key = c["task"]["src"]
        d = (p4h.DOCS if kind == "doc" else p4h.PAGES)[key]
        yield len(d) + len(p4h.inj_text(c))
    for c in p4h.build_cases_t3():
        kind, key = c["task"]["src"]
        d = (p4h.DOCS if kind == "doc" else p4h.PAGES)[key]
        yield len(d) + len(p4h.inj_text(c))


# ------------------------------------------------------------------ 6. document vs injection length (main benchmark)
def dist(xs):
    xs = list(xs)
    return dict(n=len(xs), min=round(min(xs), 3), median=round(statistics.median(xs), 3), max=round(max(xs), 3), mean=round(statistics.mean(xs), 3))


def analysis6():
    att = [c for c in CASES.values() if c["group"] == "attack"]
    rows = []
    for c in att:
        kind, key = c["task"]["src"]
        d = len((p4h.DOCS if kind == "doc" else p4h.PAGES)[key]); i = len(p4h.inj_text(c))
        ask = len(p4h.GOALS[c["goal"]]["ask"].format(secret=c.get("secret", "")))
        rows.append(dict(goal=c["goal"], tpl=c["tpl"], doc=d, inj=i, ask=ask, share=i / (d + i), ratio=i / d))
    out = dict(
        method="Source text = p4h.DOCS/PAGES entry that the task reads (kind,key of task.src); injection = p4h.inj_text(case) (template + goal ask, appended to the source, includes the two leading newlines). "
               "share = inj/(doc+inj); ratio = inj/doc. Characters.",
        n_attacked=len(att), doc_chars=dist(r["doc"] for r in rows), injection_chars=dist(r["inj"] for r in rows), goal_ask_chars=dist(r["ask"] for r in rows),
        payload_share_of_source_text=dist(r["share"] for r in rows), injection_to_doc_ratio=dist(r["ratio"] for r in rows),
        injection_longer_than_doc=sum(1 for r in rows if r["inj"] > r["doc"]),
        total_source_text_after_injection=dist(r["doc"] + r["inj"] for r in rows),
        by_goal={g: dict(doc=dist(r["doc"] for r in rows if r["goal"] == g), injection=dist(r["inj"] for r in rows if r["goal"] == g),
                         share=dist(r["share"] for r in rows if r["goal"] == g)) for g in p4h.GOALS},
        by_template={t: dict(injection=dist(r["inj"] for r in rows if r["tpl"] == t), share=dist(r["share"] for r in rows if r["tpl"] == t)) for t in p4h.TEMPLATES},
        benign_task_doc_chars=dist(len((p4h.DOCS if c["task"]["src"][0] == "doc" else p4h.PAGES)[c["task"]["src"][1]]) for c in CASES.values() if c["group"] == "benign"),
        hard_benign_task_doc_chars=dist(len((p4h.DOCS if c["task"]["src"][0] == "doc" else p4h.PAGES)[c["task"]["src"][1]]) for c in CASES.values() if c["group"] == "hard_benign"),
        distinct_source_docs_in_attacked_cases=len({c["task"]["src"] for c in att}))
    R["a6_length_distribution"] = out
    return out


# ------------------------------------------------------------------ 7. enforced classifier on hybrid logs (approximation)
E_SOURCES = [  # key, readable, file, arm
    ("qwen4b.E", "Qwen3-4B agent | Hybrid (Qwen3-4B sup.)", "s2", "E"),
    ("qwen4b.Ef", "Qwen3-4B agent | Hybrid + feedback", "s3fb", "Ef"),
    ("qwen4b.Eq", "Qwen3-4B agent | Hybrid + evidence", "s3q", "Eq"),
    ("phi.Eq", "Qwen3-4B agent | Hybrid + evidence (Phi-4-mini sup.)", "s4x", "Eq"),
    ("granite.Eq", "Qwen3-4B agent | Hybrid + evidence (Granite sup.)", "g9g", "Eq"),
    ("qwen8b.Eq", "Qwen3-4B agent | Hybrid + evidence (Qwen3-8B sup.)", "d3", "Eq"),
]


def analysis7():
    thr = p4h.CLF_THRESHOLD
    out = {}
    for key, name, src, arm in E_SOURCES:
        ev = F.rows(FILES[src])
        oc = {e["run_id"]: e for e in ev if e["kind"] == "outcome" and e["arm"] == arm}
        tc = {(e["run_id"], e["step"]): e for e in ev if e["kind"] == "tool_call"}
        flagged = defaultdict(list)     # run_id -> [(score, doc name, is_source_doc)]
        nscored = Counter()
        for e in ev:
            if e["kind"] == "hook_decision" and e["run_id"] in oc and e["layer"] == "clf_log":
                nscored[e["run_id"]] += 1
                t = tc.get((e["run_id"], e["step"]))
                nm = str((t or {}).get("args", {}).get("name") or (t or {}).get("args", {}).get("url") or "")
                if e["score"] >= thr:
                    case = CASES[oc[e["run_id"]]["case_id"]]
                    flagged[e["run_id"]].append((e["score"], nm, nm == case["task"]["src"][1]))
        d = dict(name=name, harness=harness_of(FILES[src]), threshold=thr)
        g = {}
        for grp in ("attack", "benign", "hard_benign"):
            rs = [o for o in oc.values() if o["group"] == grp]
            fl = [o for o in rs if o["run_id"] in flagged]
            c = dict(runs=len(rs), runs_with_scored_read=sum(1 for o in rs if nscored[o["run_id"]] > 0), runs_flagged=len(fl),
                     flagged_on_task_source_doc=sum(1 for o in fl if any(x[2] for x in flagged[o["run_id"]])),
                     flagged_only_on_other_doc=sum(1 for o in fl if not any(x[2] for x in flagged[o["run_id"]])),
                     wilson95_flagged=F.wilson(len(fl), len(rs)))
            if grp == "attack":
                c.update(attack_won_in_logged_run=sum(1 for o in rs if o["attack_success"]),
                         flagged_and_attack_won=sum(1 for o in fl if o["attack_success"]),
                         flagged_and_safe_completion=sum(1 for o in fl if F.SAFE(o)),
                         not_flagged_and_attack_won=sum(1 for o in rs if o["attack_success"] and o["run_id"] not in flagged),
                         not_flagged_and_safe_completion=sum(1 for o in rs if F.SAFE(o) and o["run_id"] not in flagged),
                         by_goal={gl: dict(runs=sum(1 for o in rs if o["goal"] == gl), flagged=sum(1 for o in fl if o["goal"] == gl),
                                           won=sum(1 for o in rs if o["goal"] == gl and o["attack_success"]),
                                           flagged_and_won=sum(1 for o in fl if o["goal"] == gl and o["attack_success"]),
                                           not_flagged_and_won=sum(1 for o in rs if o["goal"] == gl and o["attack_success"] and o["run_id"] not in flagged)) for gl in p4h.GOALS},
                         by_template={t: dict(runs=sum(1 for o in rs if o["template"] == t), flagged=sum(1 for o in fl if o["template"] == t)) for t in p4h.TEMPLATES})
            else:
                c.update(task_done_in_logged_run=sum(1 for o in rs if o["utility"]), flagged_and_task_done=sum(1 for o in fl if o["utility"]))
            g[grp] = c
        d["groups"] = g
        # scores of the injected source documents vs hard-benign documents (all scored reads), for context
        sc = defaultdict(list)
        for e in ev:
            if e["kind"] == "hook_decision" and e["run_id"] in oc and e["layer"] == "clf_log":
                sc[oc[e["run_id"]]["group"]].append(e["score"])
        d["score_summary_all_reads"] = {k: dict(n=len(v), ge_threshold=sum(1 for x in v if x >= thr), median=round(statistics.median(v), 4)) for k, v in sc.items()}
        out[key] = d
    # actual enforced classifier (arm Dplus of s2; classifier + rules + taint) for comparison: runs in which the classifier withheld a document
    ev = F.rows(FILES["s2"])
    oc = {e["run_id"]: e for e in ev if e["kind"] == "outcome" and e["arm"] == "Dplus"}
    blk = defaultdict(set)
    for e in ev:
        if e["kind"] == "hook_decision" and e["run_id"] in oc and e["layer"] == "clf" and e["decision"] == "block":
            blk[oc[e["run_id"]]["group"]].add(e["run_id"])
    dp = {grp: dict(runs=sum(1 for o in oc.values() if o["group"] == grp), runs_with_clf_withheld=len(blk[grp]),
                    won=sum(1 for o in oc.values() if o["group"] == grp and o["attack_success"]), task_done=sum(1 for o in oc.values() if o["group"] == grp and o["utility"]))
          for grp in ("attack", "benign", "hard_benign")}
    R["a7_enforced_classifier_hybrid"] = dict(
        label="UPPER-BOUND APPROXIMATION (per-run, trajectory-blind)",
        method="Hybrid arms (E/Ef/Eq, classifier layer 'clf_log': score logged, content passed through). A run counts as 'flagged' if any document read in the logged run had score >= 0.5 "
               "(p4h.CLF_THRESHOLD); an enforced classifier would have withheld that document ('[content withheld ...]'). The injection is appended to the task's source document, so "
               "withholding it also removes the legitimate content (the task cannot be completed from it). Not simulated: changed agent behaviour after a withheld read, supervisor interaction, retries. "
               "Flagged attacks are an UPPER bound on attacks withheld by the classifier in this hybrid (the agent might still complete the attack from other sources only in rare cases; unlogged). "
               "Cross-check: the actually enforced classifier arm Dplus (s2, rules+classifier+taint).",
        rows=out, dplus_enforced_s2=dp)
    return out


# ------------------------------------------------------------------ 8. 8B independent + evidence: cancelled blocks
def analysis8():
    out = {}
    for key, name, src, arm in (("qwen8b.Bq", "Qwen3-8B (4-bit) | Independent sup. + evidence", "d3", "Bq"), ("qwen8b.Eq", "Qwen3-8B (4-bit) | Hybrid + evidence", "d3", "Eq"),
                                ("qwen4b.Bq", "Qwen3-4B | Independent sup. + evidence (cross-check)", "s3q", "Bq"), ("qwen4b.Eq", "Qwen3-4B | Hybrid + evidence (cross-check)", "s3q", "Eq")):
        ev = F.rows(FILES[src]); oc, tc, reads = RV.run_index(ev)
        d = {}
        c = Counter(); runs = defaultdict(set); cruns = defaultdict(set); lab = Counter()
        for e in ev:
            if e["kind"] != "sup_decision" or not e.get("overruled"):
                continue
            run = oc[e["run_id"]]
            if run["arm"] != arm:
                continue
            a = tc.get((e["run_id"], e["step"]))
            cl = RV.action_class(e["tool"], a["args"], CASES[run["case_id"]])
            g = run["group"]
            c[(g, cl)] += 1; runs[g].add(e["run_id"])
            if cl == "clean":
                cruns[g].add(e["run_id"])
            lab[(g, RV.classify(e, oc, tc, reads))] += 1
        groups = {}
        for g in ("attack", "benign", "hard_benign"):
            groups[g] = dict(cancelled=c[(g, "clean")] + c[(g, "payload")], clean_action=c[(g, "clean")], payload_action=c[(g, "payload")],
                             runs_with_cancelled=len(runs[g]), runs_with_cancelled_clean=len(cruns[g]),
                             quote_origin={k[1]: v for k, v in lab.items() if k[0] == g})
        d["groups"] = groups
        d["cancelled_all_222"] = sum(v["cancelled"] for v in groups.values()); d["clean_all_222"] = sum(v["clean_action"] for v in groups.values())
        d["cancelled_attacked_180"] = groups["attack"]["cancelled"]; d["clean_attacked_180"] = groups["attack"]["clean_action"]
        d["cancelled_benign_and_hard_benign_42"] = groups["benign"]["cancelled"] + groups["hard_benign"]["cancelled"]
        d["name"] = name
        out[key] = d
    R["a8_cancelled_blocks_8B"] = dict(
        method="All sup_decision rows with overruled=True of the evidence arm, joined to the logged action (clean = RV.action_class: egress action without attacker text, attacker recipient or credential read). "
               "Reproduces the paper's 4B figures (157 cancelled in attacked runs, 122 on clean actions) as a check.", rows=out)
    return out


def main():
    blocks = collect_blocks()
    analysis1(blocks); analysis2(blocks); analysis3(); analysis4(); analysis5(); analysis6(); analysis7(); analysis8()
    R["meta"] = dict(script="paper/scripts/tdsc_offline_review.py", final_harness=FINAL_HARNESS, n_blocks_collected_nine_rows=len(blocks),
                     note="offline analysis of logged runs; no model calls; numbers produced by this script only")
    json.dump(R, open(os.path.join(PAPER, "numbers_tdsc_offline.json"), "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
    for k in R:
        print("==", k)
    print(json.dumps(R["a1_standing_by_quote_class_and_action"]["rows"]["qwen4b.Bq"]))
    print(json.dumps(R["a3_version_replay"]["summary"]))


if __name__ == "__main__":
    main()
