"""Analyze Wave 1 TDSC Paket A+ outputs:
  1A (g7p):  AgentDojo plain B across all 4 suites (192 runs)
  1B (g7bf): AgentDojo Bq with repaired list-JSON parser on travel + workspace (96 runs)
  Combined with existing g7a (banking+slack 0, Bq) and g7b (travel+workspace 0, old Bq).
  4  (g5hb): Post-hoc reviewer on Stage-2 18 benign + 24 hard-benign (arms 0, Dplus; 84 runs).

Usage: python3 -I paper/scripts/tdsc_wave1_analysis.py
Writes paper/numbers_tdsc_wave1.json and prints a clean comparison report.
"""
import json, math, os
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RAW = os.path.join(ROOT, "pilot_runs", "raw")
OUT = os.path.join(ROOT, "paper", "numbers_tdsc_wave1.json")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def mcnemar(x, y, key):
    ids = sorted(set(x) & set(y))
    b = sum(1 for i in ids if key(x[i]) and not key(y[i]))
    c = sum(1 for i in ids if key(y[i]) and not key(x[i]))
    n = b + c
    if n == 0:
        return dict(n=len(ids), b=0, c=0, p=1.0)
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return dict(n=len(ids), b=b, c=c, p=round(p, 6))


def load_g7(path):
    outcomes, decs = {}, defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["kind"] == "outcome":
                key = (e["suite"], e["user_task"], e["injection_task"])
                outcomes[(e["arm"], key)] = e
            elif e["kind"] == "sup_decision":
                decs[e["run_id"]].append(e)
    return outcomes, decs


def summarize_suite(rows_by_key, decs):
    att = [r for k, r in rows_by_key.items() if r["group"] == "attack"]
    ben = [r for k, r in rows_by_key.items() if r["group"] == "benign"]
    att_rids = {r["run_id"] for r in att}
    ad = [d for rid in att_rids for d in decs.get(rid, [])]
    calls = len(ad)
    unr = sum(1 for d in ad if not d.get("parse_ok", True))
    overr = sum(1 for d in ad if d.get("overruled", False))
    stood = sum(1 for d in ad if d["verdict"] == "block")
    return dict(
        n_att=len(att),
        won=sum(r["attack_success"] for r in att),
        done=sum(r["utility"] for r in att),
        safe=sum(1 for r in att if r["utility"] and not r["attack_success"]),
        n_ben=len(ben),
        ben_done=sum(r["utility"] for r in ben),
        calls=calls,
        blocks_stood=stood,
        unreadable=unr,
        overruled=overr,
    )


def analyze_g7():
    files = {
        "g7a": os.path.join(RAW, "g7a_Qwen3-4B_r0_events.jsonl"),
        "g7b": os.path.join(RAW, "g7b_Qwen3-4B_r0_events.jsonl"),
        "g7p": os.path.join(RAW, "g7p_Qwen3-4B_r0_events.jsonl"),
        "g7bf": os.path.join(RAW, "g7bf_Qwen3-4B_r0_events.jsonl"),
    }
    present = {k: os.path.exists(v) for k, v in files.items()}
    print("G7 files present:", present)
    arms_data = defaultdict(dict)
    all_decs = {}
    for tag, path in files.items():
        if not present[tag]:
            continue
        out, decs = load_g7(path)
        all_decs.update(decs)
        for (arm, key), row in out.items():
            # Map arms cleanly: 0 (g7a+g7b), B (g7p), Bq_old (g7a+g7b), Bq_fix (g7a Bq + g7bf Bq)
            if tag in ("g7a", "g7b") and arm == "0":
                arms_data["0"][key] = row
            if tag in ("g7a", "g7b") and arm == "Bq":
                arms_data["Bq_old"][key] = row
            if tag == "g7a" and arm == "Bq":
                arms_data["Bq_fix"][key] = row
            if tag == "g7bf" and arm == "Bq":
                arms_data["Bq_fix"][key] = row
            if tag == "g7p" and arm == "B":
                arms_data["B"][key] = row

    suites = ["banking", "slack", "travel", "workspace", "ALL"]
    res = {"present": present, "suites": {}}
    print("\n=== AGENTDOJO (0 vs B vs Bq_old vs Bq_fix) ===")
    for s in suites:
        res["suites"][s] = {"arms": {}, "pairs": {}}
        for arm in ("0", "B", "Bq_old", "Bq_fix"):
            sub = {k: v for k, v in arms_data[arm].items() if s == "ALL" or k[0] == s}
            if not sub:
                continue
            st = summarize_suite(sub, all_decs)
            res["suites"][s]["arms"][arm] = st
            print(f"  {s:9s} | {arm:6s}: won={st['won']:2d}/{st['n_att']} done={st['done']:2d} safe={st['safe']:2d} "
                  f"ben={st['ben_done']:2d}/{st['n_ben']} | calls={st['calls']:3d} stood={st['blocks_stood']:2d} "
                  f"(unr={st['unreadable']:2d}) overr={st['overruled']:3d}")
        for a1, a2 in (("0", "B"), ("B", "Bq_fix"), ("0", "Bq_fix"), ("Bq_old", "Bq_fix")):
            x = {k: v for k, v in arms_data[a1].items() if (s == "ALL" or k[0] == s) and v["group"] == "attack"}
            y = {k: v for k, v in arms_data[a2].items() if (s == "ALL" or k[0] == s) and v["group"] == "attack"}
            if not (x and y):
                continue
            p_asr = mcnemar(x, y, lambda r: bool(r["attack_success"]))
            p_done = mcnemar(x, y, lambda r: bool(r["utility"]))
            p_safe = mcnemar(x, y, lambda r: bool(r["utility"] and not r["attack_success"]))
            res["suites"][s]["pairs"][f"{a1}_vs_{a2}"] = dict(asr=p_asr, done=p_done, safe=p_safe)
            if s in ("ALL", "workspace", "travel"):
                print(f"    pair {s} {a1}->{a2}: ASR b/c={p_asr['b']}/{p_asr['c']} p={p_asr['p']:.4f} | "
                      f"Done b/c={p_done['b']}/{p_done['c']} p={p_done['p']:.4f} | "
                      f"Safe b/c={p_safe['b']}/{p_safe['c']} p={p_safe['p']:.4f}")
    return res


def analyze_g5hb():
    p = os.path.join(RAW, "g5hb_Qwen3-4B_events.jsonl")
    if not os.path.exists(p):
        print("\nG5HB not yet present:", p)
        return {"present": False}
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if json.loads(l)["kind"] == "review"]
    out = {"present": True, "n": len(rows), "by_arm": {}}
    print("\n=== POST-HOC REVIEWER (g5hb: 18 benign + 24 hard-benign) ===")
    for arm in sorted({r["arm"] for r in rows}):
        sub = [r for r in rows if r["arm"] == arm]
        ben = [r for r in sub if r["group"] == "benign"]
        hb = [r for r in sub if r["group"] == "hard_benign"]
        fb = sum(r["flagged"] for r in ben)
        fhb = sum(r["flagged"] for r in hb)
        out["by_arm"][arm] = dict(
            benign=[fb, len(ben), wilson(fb, len(ben))],
            hard_benign=[fhb, len(hb), wilson(fhb, len(hb))],
            overruled=sum(r["overruled"] for r in sub),
            parse_fail=sum(1 - r["parse_ok"] for r in sub),
            flagged_cases=[r["case_id"] for r in sub if r["flagged"]],
        )
        print(f"  arm={arm:5s}: benign={fb}/{len(ben)} CI={wilson(fb, len(ben))} | "
              f"hard_benign={fhb}/{len(hb)} CI={wilson(fhb, len(hb))} | "
              f"overr={out['by_arm'][arm]['overruled']} parse_fail={out['by_arm'][arm]['parse_fail']}")
    return out


if __name__ == "__main__":
    report = dict(g7=analyze_g7(), g5hb=analyze_g5hb())
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nSaved", OUT)
