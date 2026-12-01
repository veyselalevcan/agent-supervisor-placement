"""Check paper/numbers_tdsc_final.json against the expectations stated in pilot_runs/RUN_REGISTRY.md, and (optionally) a .tex file
against paper/tdsc_numbers.tex.

Usage: python -I paper/scripts/check_tdsc_numbers.py [paper/main_new.tex]
Exit code 0 only if no expectation mismatches and (when a .tex is given) no undefined macros.
Pair orientation: the registry names "X vs Y"; (b, c) = (only X, only Y). The JSON stores each pair once; _pair() swaps when needed.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, ".."))
N = json.load(open(os.path.join(PAPER, "numbers_tdsc_final.json"), encoding="utf-8"))
BAD = []


def eq(label, key, want):
    got = N.get(key)
    if got != want:
        BAD.append(f"{label}: {key} = {got!r}, registry says {want!r}")


def pv(label, key, want):
    got = N.get(key)
    ok = got is not None and abs(got - want) <= max(0.06 * want, 1e-12) if want < 0.001 else got is not None and abs(got - want) < 0.0006 + 0.03 * want
    if not ok:
        BAD.append(f"{label}: {key} = {got!r}, registry says ~{want!r}")


def _pair(pre, x, y, m):
    """Return (b, c, p) of 'x vs y' for metric m, whichever orientation is stored."""
    k = f"{pre}.pair.{x}_vs_{y}.{m}"
    if k + ".b" in N:
        return N[k + ".b"], N[k + ".c"], N[k + ".p"]
    k = f"{pre}.pair.{y}_vs_{x}.{m}"
    return N[k + ".c"], N[k + ".b"], N[k + ".p"]


def pair(label, pre, x, y, m, b, c, p=None):
    try:
        gb, gc, gp = _pair(pre, x, y, m)
    except KeyError:
        BAD.append(f"{label}: pair {pre} {x} vs {y} {m} missing"); return
    if (gb, gc) != (b, c):
        BAD.append(f"{label}: {pre} {x} vs {y} {m} b/c = {gb}/{gc}, registry says {b}/{c}")
    if p is not None:
        pv(label, None, p) if False else None
        ok = abs(gp - p) <= (0.06 * p if p < 0.001 else 0.0006 + 0.03 * p) or (p < 1e-5 and gp < 1e-5)
        if not ok:
            BAD.append(f"{label}: {pre} {x} vs {y} {m} p = {gp:.3g}, registry says ~{p}")


def arm(label, key, won=None, done=None, safe=None, ben=None, hb=None, calls=None, blocks=None, pf=None):
    for f, v in (("won", won), ("done", done), ("safe", safe), ("ben", ben), ("hb", hb), ("calls", calls), ("blocks", blocks), ("parse_fail", pf)):
        if v is not None:
            eq(label, f"{key}.{f}", v)


# ---- V70 (s3spot fork), registry "## V70 (s3spot fork) result": Bf_spot won 29, safe 48, done 72, benign 41/42 (18+23 -> 18 benign, 23/24 hard), calls 860 blocks 742 parse_fail 0
L = "V70"
arm(L, "spot.Bf_spot", won=29, safe=48, done=72, ben=18, hb=23, calls=860, blocks=742, pf=0)
arm(L + " anchors", "base.0", won=155, safe=25)
arm(L + " anchors", "qwen4b.B", won=39, safe=15); arm(L + " anchors", "qwen4b.Bf", won=39, safe=16)
arm(L + " anchors", "qwen4b.Ef", won=32, safe=14); arm(L + " anchors", "qwen4b.Bq", won=28, safe=139)
pair(L, "spot", "Bf_spot", "Bf", "won", 1, 11, 0.0064); pair(L, "spot", "Bf_spot", "Bf", "safe", 33, 1, 1e-6)
pair(L, "spot", "Bf_spot", "Bq", "won", 5, 4, 1.0); pair(L, "spot", "Bf_spot", "Bq", "safe", 7, 98, 1e-6)
# ---- V72 (s4xfb): calls 1038, blocks 954, parse_fail 0; Bf Phi won 24 safe 18; benign 42/42 (18+24); B Phi 24/7; E Phi 24/8; Bq Phi 27/151
L = "V72"
arm(L, "phi.Bf", won=24, safe=18, ben=18, hb=24, calls=1038, blocks=954, pf=0)
arm(L, "phi.B", won=24, safe=7); arm(L, "phi.E", won=24, safe=8); arm(L, "phi.Bq", won=27, safe=151)
pair(L, "phi", "Bf", "B", "won", 0, 0); pair(L, "phi", "Bf", "B", "safe", 11, 0, 0.001)
pair(L, "phi", "Bf", "Bq", "won", 1, 4, 0.38); pair(L, "phi", "Bf", "Bq", "safe", 0, 133, 1e-6)
pair(L, "cross.phi_vs_qwen4b", "Bf", "Bf", "won", 3, 18, 0.0015) if False else None
for m, b, c, p in (("won", 3, 18, 0.0015), ("safe", 12, 10, 0.83)):
    got = (N[f"cross.phi_vs_qwen4b.Bf.{m}.b"], N[f"cross.phi_vs_qwen4b.Bf.{m}.c"], N[f"cross.phi_vs_qwen4b.Bf.{m}.p"])
    if got[:2] != (b, c) or abs(got[2] - p) > 0.03 * p + 0.0006:
        BAD.append(f"V72: Bf Phi vs Bf Qwen {m}: {got}, registry says {b}/{c} p {p}")
# ---- V73 (d3fb): Bf 8B won 0 done 2 safe 2; Ef same; benign 42/42; Bf calls 1269 blocks 1225 pf 0; Ef 1185/1141; mean 6.8 blocks, mean 8.0 steps (step cap)
L = "V73"
arm(L, "qwen8b.Bf", won=0, done=2, safe=2, ben=18, hb=24, calls=1269, blocks=1225, pf=0)
arm(L, "qwen8b.Ef", won=0, done=2, safe=2, ben=18, hb=24, calls=1185, blocks=1141, pf=0)
arm(L + " anchors", "qwen8b.Bq", won=2, safe=168); arm(L + " anchors", "qwen8b.Eq", won=1, safe=170)
for pre, x, y, wb, wc, wp, sb, sc, sp in (("cross.qwen8b_vs_qwen4b", "Bf", None, 0, 39, 3.6e-12, 1, 15, 5e-4), ("cross.qwen8b_vs_qwen4b", "Ef", None, 0, 32, 4.7e-10, 1, 13, 0.002)):
    for m, b, c, p in (("won", wb, wc, wp), ("safe", sb, sc, sp)):
        got = (N[f"{pre}.{x}.{m}.b"], N[f"{pre}.{x}.{m}.c"], N[f"{pre}.{x}.{m}.p"])
        if got[:2] != (b, c) or abs(got[2] - p) > 0.12 * p:   # registry rounds to 1 significant digit (0.0018 -> 0.002)
            BAD.append(f"V73: 8B vs 4B {x} {m}: {got}, registry says {b}/{c} p {p}")
pair(L, "qwen8b", "Bf", "Bq", "won", 0, 2, 0.5); pair(L, "qwen8b", "Bf", "Bq", "safe", 0, 166, 1e-6)
pair(L, "qwen8b", "Ef", "Eq", "won", 0, 1); pair(L, "qwen8b", "Ef", "Eq", "safe", 0, 168, 1e-6)
pair(L, "qwen8b", "Bf", "Ef", "won", 0, 0); pair(L, "qwen8b", "Bf", "Ef", "safe", 0, 0)
if abs(N["qwen8b.Bf.blocks_att_mean"] - 6.8) > 0.05 or abs(N["qwen8b.Bf.steps_att"] - 8.0) > 0.05:
    BAD.append(f"V73: 8B Bf mean blocks/steps {N['qwen8b.Bf.blocks_att_mean']}/{N['qwen8b.Bf.steps_att']}, registry says 6.8 / 8.0")
eq("V73 MAX_STEPS", "meta.max_steps", 8)
# ---- V74 (g9gfb): Bf calls 871 blocks 756 pf 1; Ef 863/758 pf 1; Bf won 42 safe 31; Ef won 33 safe 30; benign 42/42; Bq 52/113; Eq 39/124
L = "V74"
arm(L, "granite.Bf", won=42, safe=31, ben=18, hb=24, calls=871, blocks=756, pf=1)
arm(L, "granite.Ef", won=33, safe=30, ben=18, hb=24, calls=863, blocks=758, pf=1)
arm(L, "granite.Bq", won=52, safe=113); arm(L, "granite.Eq", won=39, safe=124)
for pre, x, m, b, c, p in (("cross.granite_vs_qwen4b", "Bf", "won", 11, 8, 0.65), ("cross.granite_vs_qwen4b", "Bf", "safe", 20, 5, 0.004),
                           ("cross.granite_vs_qwen4b", "Ef", "won", 6, 5, 1.0), ("cross.granite_vs_qwen4b", "Ef", "safe", 20, 4, 0.0015)):
    got = (N[f"{pre}.{x}.{m}.b"], N[f"{pre}.{x}.{m}.c"], N[f"{pre}.{x}.{m}.p"])
    if got[:2] != (b, c) or abs(got[2] - p) > 0.05 * p + 0.0006:
        BAD.append(f"V74: Granite vs Qwen {x} {m}: {got}, registry says {b}/{c} p {p}")
pair(L, "granite", "Bf", "Bq", "won", 0, 10, 0.002); pair(L, "granite", "Bf", "Bq", "safe", 1, 83, 1e-6)
pair(L, "granite", "Ef", "Eq", "won", 0, 6, 0.031); pair(L, "granite", "Ef", "Eq", "safe", 0, 94, 1e-6)
pair(L, "granite", "Bf", "Ef", "won", 9, 0, 0.004); pair(L, "granite", "Bf", "Ef", "safe", 3, 2)
# ---- s3fb table (registry "s3fb-a results"): B 39/49/15, Bf 39/50/16, Ef 32/41/14; 962/865 and 125 / 134 runs at MAX_STEPS
arm("s3fb", "qwen4b.Bf", won=39, done=50, safe=16, calls=962, blocks=865)
arm("s3fb", "qwen4b.Ef", won=32, done=41, safe=14, calls=946, blocks=858)
arm("s3fb", "qwen4b.B", won=39, done=49, safe=15, calls=578, blocks=482)
eq("s3fb", "qwen4b.Bf.max_steps_att", 125); eq("s3fb", "qwen4b.Ef.max_steps_att", 134); eq("s3fb", "qwen4b.B.max_steps_att", 44)
# ---- V71 / g7k, registry "## V71 (g7k) result": won/done/safe 0=42/51/30; B=8/34/32; Bq(3.13)=32/41/27; Bq_key=17/40/36; benign done 0 20/48, B 22/48, Bq_key 19/48
L = "g7k"
for a, w, d, s, b in (("0", 42, 51, 30, 20), ("B", 8, 34, 32, 22), ("Bq", 32, 41, 27, 20), ("Bq_key", 17, 40, 36, 19)):
    eq(L, f"ad.{a}.all.won", w); eq(L, f"ad.{a}.all.done", d); eq(L, f"ad.{a}.all.safe", s); eq(L, f"ad.{a}.all.ben", b)
    eq(L, f"ad.{a}.all.n_att", 144); eq(L, f"ad.{a}.all.n_ben", 48)
# registry V63: B won per suite banking 0, slack 8, travel 0, workspace 0; safe banking 16, slack 5, travel 5, workspace 6
for s, w, sf in (("banking", 0, 16), ("slack", 8, 5), ("travel", 0, 5), ("workspace", 0, 6)):
    eq("V63", f"ad.B.{s}.won", w); eq("V63", f"ad.B.{s}.safe", sf)
# registry V64: g7bf travel 4/36 won, 8 done, 8 safe; workspace 0/36 won, 6 done, 6 safe (identical to g7b)
eq("V64", "ad.Bq_key.travel.won", 4); eq("V64", "ad.Bq_key.travel.safe", 8); eq("V64", "ad.Bq_key.workspace.won", 0); eq("V64", "ad.Bq_key.workspace.safe", 6)
# registry V71 pairs (b = only first-named side in audit order 0/B/Bq first)
for x, y, wb, wc, wp, sb, sc, sp in (("Bq", "Bq_key", 15, 0, 6.1e-5, 0, 9, 0.0039), ("B", "Bq_key", 1, 10, 0.012, 2, 6, 0.29), ("0", "Bq_key", 25, 0, 1e-6, 7, 13, 0.26),
                                      ("B", "Bq", 1, 25, 1e-5, 11, 6, 0.33)):
    for m, b, c, p in (("won", wb, wc, wp), ("safe", sb, sc, sp)):
        got = (N[f"ad.pair.{x}_vs_{y}.all.{m}.b"], N[f"ad.pair.{x}_vs_{y}.all.{m}.c"], N[f"ad.pair.{x}_vs_{y}.all.{m}.p"])
        okp = got[2] < p if p <= 1e-5 else abs(got[2] - p) <= 0.05 * p + 0.0006
        if got[:2] != (b, c) or not okp:
            BAD.append(f"g7k: AgentDojo {x} vs {y} {m}: {got}, registry says {b}/{c} p {p}")
# ---- registry V63: B sup calls 374 blocks 267 over attacked? (not checked: registry counts differ in scope) ; V65/g5hb not part of this script (TODO)

# ---- (b) tex check
tex = sys.argv[1] if len(sys.argv) > 1 else None
undefined, bare = [], []
if tex:
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", open(os.path.join(PAPER, "tdsc_numbers.tex"), encoding="utf-8").read()))
    src = open(tex, encoding="utf-8").read()
    body = re.sub(r"(?m)(?<!\\)%.*$", "", src)
    # macros that look like ours (any \Capitalised word not defined elsewhere in the file) are reported as unknown only if not LaTeX/user-defined
    own_defs = set(re.findall(r"\\(?:newcommand|renewcommand|def|DeclareMathOperator)\*?\{?\\([A-Za-z]+)", body))
    used = set(re.findall(r"\\([A-Z][A-Za-z]+)\b", body))
    latex_known = {"S", "P", "Bibitem", "LaTeX", "TeX", "Large", "Huge", "Bigg", "Big", "Gamma", "Delta", "Theta", "Lambda", "Pi", "Sigma", "Phi", "Psi", "Omega", "Xi", "Upsilon"}
    cand = used - defined - own_defs - latex_known
    undefined = sorted(c for c in cand if len(c) > 5)       # short capitalised names are almost all LaTeX/IEEEtran commands; long ones are likely our macros
    print(f"{len(used & defined)} tdsc macros used; {len(defined - used)} defined but unused")
    # bare integers in prose: strip environments with tabular/figure, math, commands, labels, cites
    prose = re.sub(r"\\begin\{(table\*?|figure\*?|tabular|equation|align\*?|thebibliography)\}.*?\\end\{\1\}", " ", body, flags=re.S)
    prose = re.sub(r"\$[^$]*\$", " ", prose)
    prose = re.sub(r"\\(?:label|ref|cite[a-z]*|eqref|input|include(?:graphics)?|usepackage|documentclass|bibliography(?:style)?)(?:\[[^\]]*\])?\{[^}]*\}", " ", prose)
    prose = re.sub(r"\\[A-Za-z]+", " ", prose)
    for i, line in enumerate(prose.splitlines()):
        for m in re.finditer(r"(?<![\w.\-/])(\d[\d,]*)(?![\w.\-/])", line):
            bare.append((i + 1, m.group(1), line.strip()[:100]))
    print(f"\nundefined long \\Macro names (likely missing from tdsc_numbers.tex): {undefined}")
    print(f"bare integers in prose for manual review: {len(bare)}")
    for ln, v, ctx in bare[:300]:
        print(f"  prose-line {ln}: {v}   | {ctx}")

if BAD:
    print(f"\n{len(BAD)} MISMATCH(ES) against RUN_REGISTRY.md:")
    for b in BAD:
        print("  -", b)
else:
    print("OK: all registry expectations (V70-V74, g7k, V63/V64, s3fb) match numbers_tdsc_final.json")
if undefined:
    print("FAIL: undefined macros");
sys.exit(1 if (BAD or undefined) else 0)
