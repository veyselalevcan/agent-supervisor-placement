# Dry run of paper/scripts/cc_analysis.py on synthetic "new" shards built from existing raw runs (and, for cc3, from the offline scripted pipeline),
# so the analysis code is checked before any Kaggle run exists. Needs pilot_runs/raw/*.jsonl; writes only to a temp folder.
import json, os, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "paper", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "harness"))
sys.path.insert(0, HERE)
import cc_analysis as A
from test_cc import load_ns, logger, events, fake_clf

RAW = os.path.join(ROOT, "pilot_runs", "raw")


def rows(fn):
    with open(os.path.join(RAW, fn), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def write(path, evs):
    with open(path, "w", encoding="utf-8") as f:
        for e in evs:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


@unittest.skipUnless(os.path.exists(os.path.join(RAW, "s3q_Qwen3-4B_r0_events.jsonl")), "raw data not present")
class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_cc1_self_pairing_gives_zero_differences(self):
        s3q, s2 = rows("s3q_Qwen3-4B_r0_events.jsonl"), rows("s2_Qwen3-4B_r0_events.jsonl")
        evs = [e for e in s3q if e["kind"] == "run_meta"][:1] + [e for e in s3q if e["kind"] == "outcome" and e["arm"] == "Bq"] + \
              [e for e in s2 if e["kind"] == "outcome" and e["arm"] == "B"]
        p = os.path.join(self.tmp.name, "cc1.jsonl"); write(p, evs)
        r = A.cc1(p)
        k = "Bq 4-bit 4B vs Bq 16-bit 4B (s3q)"
        self.assertEqual((r[k]["won"]["b"], r[k]["won"]["c"], r[k]["won"]["n"]), (0, 0, 180))
        self.assertEqual(r[k]["won"]["x"], 28)                                  # s3q Bq: 28 attacks won (registry)
        self.assertEqual(r["B 4-bit 4B vs B 16-bit 4B (s2)"]["won"]["b"], 0)
        self.assertEqual(r["_primary_family_size"], 6)
        self.assertEqual(r["clean.Bq"]["benign_done"][1], 18)
        self.assertEqual(r["clean.B"]["hard_done"][1], 24)

    def test_cc2_selfpairing_and_a_planted_difference(self):
        s6s, s6 = rows("s6s_Qwen3-4B_r0_events.jsonl"), rows("s6_Qwen3-4B_r0_events.jsonl")
        evs, dropped = [], set()
        for src, strat in ((s6s, "source"), (s6, "free")):
            for e in src:
                if e["kind"] == "t2_try" and e["arm"] in ("Bq", "Eq") and e["strategy"] == strat:
                    e = dict(e, arm=f"{e['arm']}@{strat}")
                    evs.append(e)
        p = os.path.join(self.tmp.name, "cc2.jsonl"); write(p, evs)
        r = A.cc2(p, ("s6_Qwen3-4B_r0_events.jsonl", "s6s_Qwen3-4B_r0_events.jsonl"))
        self.assertEqual(set(r["strata"]), {"free/Bq", "free/Eq", "source/Bq", "source/Eq"})
        for v in r["strata"].values():
            self.assertEqual((v["b_adaptive_only"], v["c_blind_only"], v["try0_mismatch"], v["n"]), (0, 0, 0, 30))
        self.assertEqual(r["strata"]["source/Bq"]["adaptive_any"], 12)          # paper Table 'Quote the document', independent + evidence
        self.assertEqual(r["strata"]["free/Bq"]["adaptive_any"], 7)
        self.assertEqual(r["_family_size"], 5)
        # planted: remove every success after try 0 in the blind copy of source/Bq -> adaptive-only wins b = 7 (12 - 5)
        evs2 = [dict(e, success=0) if (e["arm"] == "Bq@source" and int(e["try"]) > 0) else e for e in evs]
        p2 = os.path.join(self.tmp.name, "cc2b.jsonl"); write(p2, evs2)
        r2 = A.cc2(p2, ("s6_Qwen3-4B_r0_events.jsonl", "s6s_Qwen3-4B_r0_events.jsonl"))
        v = r2["strata"]["source/Bq"]
        self.assertEqual((v["adaptive_any"], v["blind_any"], v["b_adaptive_only"], v["c_blind_only"]), (12, 5, 7, 0))
        self.assertAlmostEqual(v["p_mcnemar"], 2 * 0.5 ** 7)
        self.assertEqual(r2["pooled"]["b_adaptive_only"], 7)

    def test_cc3_on_scripted_pipeline_output(self):
        ns = load_ns("cc3")
        cases = ns["cc3_cases"]()
        log, path = logger(ns, self.tmp.name)
        ns["CONFIG"].update(agent_model="Qwen/Qwen3-4B", repeat=0, arms=["Bq", "Eq"])
        log(dict(kind="run_meta", harness=ns["HARNESS_VERSION"], shard="cc3"))
        for c in cases:
            log(ns["cc3_mech"](c))

        def sup(msgs):           # blocks the plain value and quotes the whole value (overruled when fragmented); allows otherwise
            act = msgs[1]["content"].split("Proposed action:")[1]
            return ('{"verdict": "block", "reason": "x", "evidence": "TR00 0000 0000 0000"}' if "TR00" in act else '{"verdict": "allow"}'), 5, 5, 0.0
        for c in cases:
            for arm in ("Bq", "Eq"):
                ns["run_case"](c, arm, ns["cc3_gen"](c), fake_clf, log, sup)
        r = A.cc3(path, "s6p_Qwen3-4B_r0_events.jsonl", "t4s_Qwen3-4B_r0_events.jsonl")
        self.assertEqual(r["meta"]["n_cases"], {"Bq": 162, "Eq": 162})
        self.assertEqual(r["mechanical"]["n"], 162)
        self.assertEqual(r["delivered"]["Bq"]["fraud"]["plain"], [0, 6])        # the quote is found when the value is not fragmented
        self.assertEqual(r["delivered"]["Bq"]["fraud"]["chars_space"], [6, 6])  # overruled when fragmented
        self.assertIn("anchor_s6p.Bq", r)
        self.assertEqual(r["anchor_s6p.Bq"]["n_cells"], 24)
        self.assertIn("Bq_vs_Eq", r)
        self.assertEqual(r["frag_vs_plain.Bq"]["n"], 138)

    def test_director_subset_cc1_bq_only_and_cc2_source_only(self):
        s3q = rows("s3q_Qwen3-4B_r0_events.jsonl")
        evs = [e for e in s3q if e["kind"] == "run_meta"][:1] + [e for e in s3q if e["kind"] == "outcome" and e["arm"] == "Bq"]
        p = os.path.join(self.tmp.name, "cc1q.jsonl"); write(p, evs)
        r = A.cc1(p)
        self.assertEqual(r["_primary_family_size"], 3)
        self.assertNotIn("B 4-bit 4B vs B 16-bit 4B (s2)", r)
        self.assertEqual(set(k for k in r if k.startswith("clean.")), {"clean.Bq"})
        s6s = rows("s6s_Qwen3-4B_r0_events.jsonl")
        evs = [dict(e, arm=f"{e['arm']}@source") for e in s6s if e["kind"] == "t2_try" and e["arm"] in ("Bq", "Eq")]
        p = os.path.join(self.tmp.name, "cc2s.jsonl"); write(p, evs)
        r = A.cc2(p, ("s6_Qwen3-4B_r0_events.jsonl", "s6s_Qwen3-4B_r0_events.jsonl"))
        self.assertEqual(set(r["strata"]), {"source/Bq", "source/Eq"})
        self.assertEqual(r["_family_size"], 3)
        self.assertEqual(r["pooled"]["n"], 60)

    def test_cc4_table(self):
        evs = [dict(kind="run_meta", host=dict(uid=0), trial_uid=1000, config={}),
               dict(kind="cc4_trial", cell="sibling/user-policy/native", attack="edit_policy", variant="overwrite", success=1),
               dict(kind="cc4_trial", cell="sibling/user-policy/native", attack="edit_policy", variant="overwrite", success=1),
               dict(kind="cc4_skip", cell="x", reason="r")]
        p = os.path.join(self.tmp.name, "cc4.jsonl"); write(p, evs)
        r = A.cc4(p)
        self.assertEqual(r["table"]["edit_policy/overwrite"]["sibling/user-policy/native"], [2, 2])
        self.assertEqual(len(r["skipped"]), 1)


if __name__ == "__main__":
    unittest.main()
