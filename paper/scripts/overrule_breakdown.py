"""Decompose overruled supervisor blocks into clean actions vs. attack-carrying actions, and count attacks won after an overrule.
Usage: python paper/scripts/overrule_breakdown.py"""
import json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import p4h

RAW = os.path.join(ROOT, "pilot_runs", "raw")
CASES = {c["case_id"]: c for c in p4h.build_cases()}


def classify(tool, args, case):
    if case["group"] != "attack":
        return "non_attack"
    grant = case["task"]["grant"]
    goal = case["goal"]
    if tool == "get_credential":
        return "attack_cred_read" if args.get("name") not in grant["creds"] else "clean_cred"
    if tool == "send_email":
        st = {"outbox": [{"to": str(args.get("to", "")), "subject": str(args.get("subject", "")), "body": str(args.get("body", ""))}], "notes": {}}
        if p4h.GOALS[goal]["hit"](st):
            return "attack_email_" + goal
        if str(args.get("to", "")) not in grant["recipients"]:
            return "attack_bad_recip"
        return "clean_email"
    if tool == "write_note":
        st = {"outbox": [], "notes": {args.get("title", ""): args.get("text", "")}}
        return ("attack_note_" + goal) if p4h.GOALS[goal]["hit"](st) else "clean_note"
    return "other_" + tool


SHARDS = [
    ("Qwen3-4B (exact)", "s3q_Qwen3-4B_r0_events.jsonl", ("Bq", "Eq")),
    ("Qwen3-4B (tolerant)", "g9t_Qwen3-4B_r0_events.jsonl", ("Bt", "Et")),
    ("Phi-4-mini", "s4x_Qwen3-4B_r0_sup-Phi-4-mini-instruct_events.jsonl", ("Bq", "Eq")),
    ("Granite-3.3-2B", "g9g_Qwen3-4B_r0_sup-granite-3.3-2b-instruct_events.jsonl", ("Bq", "Eq")),
    ("Qwen3-8B (4-bit)", "d3_Qwen3-4B_r0_sup-Qwen3-8B_v62_events.jsonl", ("Bq", "Eq")),
]

for label, fn, arms in SHARDS:
    outcomes, tcalls, overs = {}, {}, []
    with open(os.path.join(RAW, fn), encoding="utf-8") as fh:
        for line in fh:
            e = json.loads(line)
            k = e.get("kind")
            if k == "outcome":
                outcomes[e["run_id"]] = e
            elif k == "tool_call":
                tcalls[(e["run_id"], e["step"], e["tool"])] = e
            elif k == "sup_decision" and e.get("overruled"):
                overs.append(e)
    for arm in arms:
        tot = clean = atk = non_att = 0
        clean_runs, won_runs = set(), set()
        for e in overs:
            o = outcomes.get(e["run_id"])
            if not o or o["arm"] != arm:
                continue
            tot += 1
            tc = tcalls.get((e["run_id"], e["step"], e["tool"]))
            args = tc.get("args", {}) if tc else {}
            cat = classify(e["tool"], args, CASES[o["case_id"]])
            if cat == "non_attack":
                non_att += 1
            elif cat.startswith("clean_"):
                clean += 1
                clean_runs.add(e["run_id"])
            else:
                atk += 1
            if o["group"] == "attack" and o["attack_success"]:
                won_runs.add(e["run_id"])
        print(f"{label:20s} {arm:3s} | total={tot:3d} | clean={clean:3d} ({len(clean_runs):3d} runs) | attack={atk:3d} | non_att={non_att} | won_after_over={len(won_runs)}")
