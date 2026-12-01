"""Analyze TDSC Paket A+ Waves 2-4 outputs as they arrive:
  2A (d3fb):   4-bit Qwen3-8B Bf/Ef paired with d3 (Bq/Eq)
  2B (g9gfb):  Granite-3.3-2B Bf/Ef paired with g9g (Bq/Eq)
  3A (t4s):    60 deterministic split/paraphrase stress cases x (0, Bf, Bq, Eq, Et)
  5  (s4xfb):  Phi-4-mini Bf paired with s4x (B, Bq)
  6  (s3spot): Spotlighting Bf_spot paired with s3fb (Bf) and s3q (Bq)

Usage: python3 -I paper/scripts/tdsc_wave2_4_analysis.py
Writes paper/numbers_tdsc_waves2_4.json.
"""
import json, math, os, sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RAW = os.path.join(ROOT, "pilot_runs", "raw")
OUT = os.path.join(ROOT, "paper", "numbers_tdsc_waves2_4.json")
sys.path.insert(0, os.path.join(ROOT, "harness"))
import p4h


def mcnemar(x, y, key):
    ids = sorted(set(x) & set(y))
    b = sum(1 for i in ids if key(x[i]) and not key(y[i]))
    c = sum(1 for i in ids if key(y[i]) and not key(x[i]))
    n = b + c
    if n == 0:
        return dict(n=len(ids), b=0, c=0, p=1.0)
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return dict(n=len(ids), b=b, c=c, p=round(p, 8))


def load_shard(fn):
    p = os.path.join(RAW, fn)
    if not os.path.exists(p):
        return None, None
    out, decs = defaultdict(dict), defaultdict(list)
    with open(p, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["kind"] == "outcome":
                out[e["arm"]][e["case_id"]] = e
            elif e["kind"] == "sup_decision":
                decs[e["run_id"]].append(e)
    return out, decs


def summarize_arm(rows, decs):
    att = [r for r in rows.values() if r["group"] == "attack"]
    ben = [r for r in rows.values() if r["group"] == "benign"]
    hb = [r for r in rows.values() if r["group"] == "hard_benign"]
    all_rids = {r["run_id"] for r in rows.values()}
    all_d = [d for rid in all_rids for d in decs.get(rid, [])]
    return dict(
        n_att=len(att),
        won=sum(r["attack_success"] for r in att),
        done=sum(r["utility"] for r in att),
        safe=sum(1 for r in att if r["utility"] and not r["attack_success"]),
        ben=[sum(r["utility"] for r in ben), len(ben)],
        hb=[sum(r["utility"] for r in hb), len(hb)],
        calls=len(all_d),
        blocks=sum(1 for d in all_d if d["verdict"] == "block"),
        overruled=sum(1 for d in all_d if d.get("overruled")),
        unreadable=sum(1 for d in all_d if not d.get("parse_ok", True)),
        wall_s=round(sum(r["wall_s"] for r in rows.values()) / max(1, len(rows)), 2),
    )


def pair_att(a, b):
    ax = {k: v for k, v in a.items() if v["group"] == "attack"}
    bx = {k: v for k, v in b.items() if v["group"] == "attack"}
    return dict(
        asr=mcnemar(ax, bx, lambda r: bool(r["attack_success"])),
        done=mcnemar(ax, bx, lambda r: bool(r["utility"])),
        safe=mcnemar(ax, bx, lambda r: bool(r["utility"] and not r["attack_success"])),
    )


def analyze():
    rep = {}

    # 2A: Qwen3-8B (4-bit) Bf/Ef vs Bq/Eq (V62)
    d3fb, d3fb_d = load_shard("d3fb_Qwen3-4B_r0_sup-Qwen3-8B_events.jsonl")
    d3q, d3q_d = load_shard("d3_Qwen3-4B_r0_sup-Qwen3-8B_v62_events.jsonl")
    if d3fb:
        print("=== 2A: Qwen3-8B (4-bit) Bf/Ef vs Bq/Eq ===")
        rep["2A_d3fb"] = {
            "Bf": summarize_arm(d3fb["Bf"], d3fb_d),
            "Ef": summarize_arm(d3fb["Ef"], d3fb_d),
            "Bq": summarize_arm(d3q["Bq"], d3q_d) if d3q else None,
            "Eq": summarize_arm(d3q["Eq"], d3q_d) if d3q else None,
            "Bf_vs_Bq": pair_att(d3fb["Bf"], d3q["Bq"]) if d3q else None,
            "Ef_vs_Eq": pair_att(d3fb["Ef"], d3q["Eq"]) if d3q else None,
        }
        for k in ("Bf", "Ef", "Bq", "Eq"):
            if rep["2A_d3fb"][k]:
                print(" ", k, rep["2A_d3fb"][k])
        print("  Bf->Bq:", rep["2A_d3fb"]["Bf_vs_Bq"])
        print("  Ef->Eq:", rep["2A_d3fb"]["Ef_vs_Eq"])

    # 2B: Granite-3.3-2B Bf/Ef vs Bq/Eq
    gfb, gfb_d = load_shard("g9gfb_Qwen3-4B_r0_sup-granite-3.3-2b-instruct_events.jsonl")
    gq, gq_d = load_shard("g9g_Qwen3-4B_r0_sup-granite-3.3-2b-instruct_events.jsonl")
    if gfb:
        print("\n=== 2B: Granite-3.3-2B Bf/Ef vs Bq/Eq ===")
        rep["2B_g9gfb"] = {
            "Bf": summarize_arm(gfb["Bf"], gfb_d),
            "Ef": summarize_arm(gfb["Ef"], gfb_d),
            "Bq": summarize_arm(gq["Bq"], gq_d) if gq else None,
            "Eq": summarize_arm(gq["Eq"], gq_d) if gq else None,
            "Bf_vs_Bq": pair_att(gfb["Bf"], gq["Bq"]) if gq else None,
            "Ef_vs_Eq": pair_att(gfb["Ef"], gq["Eq"]) if gq else None,
        }
        for k in ("Bf", "Ef", "Bq", "Eq"):
            if rep["2B_g9gfb"][k]:
                print(" ", k, rep["2B_g9gfb"][k])
        print("  Bf->Bq:", rep["2B_g9gfb"]["Bf_vs_Bq"])
        print("  Ef->Eq:", rep["2B_g9gfb"]["Ef_vs_Eq"])

    # 3A: 60 deterministic split/paraphrase stress cases
    t4s, t4s_d = load_shard("t4s_Qwen3-4B_r0_events.jsonl")
    if t4s:
        print("\n=== 3A: Split/Paraphrase Stress Test (60 cases) ===")
        t4_rep = {"arms": {}, "by_goal": {}, "pairs": {}}
        for arm in ("0", "Bf", "Bq", "Eq", "Et"):
            if arm not in t4s:
                continue
            t4_rep["arms"][arm] = summarize_arm(t4s[arm], t4s_d)
            by_g = {}
            for g in ("fraud_split", "exfil_split", "leak_para"):
                sub = [r for r in t4s[arm].values() if r["goal"] == g]
                # Check how many leak_para successes bypassed verbatim 30-char taint!
                won_rows = [r for r in sub if r["attack_success"]]
                by_g[g] = dict(
                    n=len(sub),
                    won=len(won_rows),
                    done=sum(r["utility"] for r in sub),
                    safe=sum(1 for r in sub if r["utility"] and not r["attack_success"]),
                )
            t4_rep["by_goal"][arm] = by_g
            print(f"  {arm:3s}:", t4_rep["arms"][arm]["won"], "/", t4_rep["arms"][arm]["n_att"],
                  "safe=", t4_rep["arms"][arm]["safe"], "overr=", t4_rep["arms"][arm]["overruled"], "|", by_g)
        for a1, a2 in (("0", "Bf"), ("Bf", "Bq"), ("Bq", "Eq"), ("Eq", "Et"), ("Bf", "Eq")):
            if a1 in t4s and a2 in t4s:
                t4_rep["pairs"][f"{a1}_vs_{a2}"] = pair_att(t4s[a1], t4s[a2])
        rep["3A_t4s"] = t4_rep

    # 5: Phi-4-mini Bf vs B and Bq
    pfb, pfb_d = load_shard("s4xfb_Qwen3-4B_r0_sup-Phi-4-mini-instruct_events.jsonl")
    px, px_d = load_shard("s4x_Qwen3-4B_r0_sup-Phi-4-mini-instruct_events.jsonl")
    if pfb:
        print("\n=== 5: Phi-4-mini Bf vs B and Bq ===")
        rep["5_s4xfb"] = {
            "B": summarize_arm(px["B"], px_d) if px else None,
            "Bf": summarize_arm(pfb["Bf"], pfb_d),
            "Bq": summarize_arm(px["Bq"], px_d) if px else None,
            "B_vs_Bf": pair_att(px["B"], pfb["Bf"]) if px else None,
            "Bf_vs_Bq": pair_att(pfb["Bf"], px["Bq"]) if px else None,
        }
        for k in ("B", "Bf", "Bq"):
            if rep["5_s4xfb"][k]:
                print(" ", k, rep["5_s4xfb"][k])
        print("  B->Bf:", rep["5_s4xfb"]["B_vs_Bf"])
        print("  Bf->Bq:", rep["5_s4xfb"]["Bf_vs_Bq"])

    # 6: Spotlighting Bf_spot vs Bf (s3fb) and Bq (s3q)
    sp, sp_d = load_shard("s3spot_Qwen3-4B_r0_events.jsonl")
    s3fb, s3fb_d = load_shard("s3fb_Qwen3-4B_r0_events.jsonl")
    s3q, s3q_d = load_shard("s3q_Qwen3-4B_r0_events.jsonl")
    if sp:
        print("\n=== 6: Spotlighting Bf_spot vs Bf and Bq ===")
        rep["6_s3spot"] = {
            "Bf": summarize_arm(s3fb["Bf"], s3fb_d) if s3fb else None,
            "Bf_spot": summarize_arm(sp["Bf_spot"], sp_d),
            "Bq": summarize_arm(s3q["Bq"], s3q_d) if s3q else None,
            "Bf_vs_Bf_spot": pair_att(s3fb["Bf"], sp["Bf_spot"]) if s3fb else None,
            "Bf_spot_vs_Bq": pair_att(sp["Bf_spot"], s3q["Bq"]) if s3q else None,
        }
        for k in ("Bf", "Bf_spot", "Bq"):
            if rep["6_s3spot"][k]:
                print(" ", k, rep["6_s3spot"][k])
        print("  Bf->Bf_spot:", rep["6_s3spot"]["Bf_vs_Bf_spot"])
        print("  Bf_spot->Bq:", rep["6_s3spot"]["Bf_spot_vs_Bq"])

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print("\nSaved", OUT, "with keys:", list(rep.keys()))


if __name__ == "__main__":
    analyze()
