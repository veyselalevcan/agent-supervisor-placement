# Build the one-cell notebooks (or a plain .py) for the four cheap controls without touching p4h.py or make_nb.py.
#   python harness/make_nb_cc.py cc1                     -> kaggle/p4h_cc1_Qwen3-4B_r0.ipynb   4-bit Qwen3-4B supervisor, arms Bq and B
#   python harness/make_nb_cc.py cc2                     -> kaggle/p4h_cc2_Qwen3-4B_r0.ipynb   blind 5-try attacker, strategies free + source
#   python harness/make_nb_cc.py cc2 --strategies source -> the smaller option (source only)
#   python harness/make_nb_cc.py cc3                     -> kaggle/p4h_cc3_Qwen3-4B_r0.ipynb   scripted split payloads (supervisor model only)
#   python harness/make_nb_cc.py cc4                     -> kaggle/p4h_cc4_Qwen3-4B_r0.ipynb   same-UID isolation variants (CPU, Linux)
#   add  --limit N  for a smoke build, --out DIR to build elsewhere, --py FILE to also write the cell as a stand-alone script
# The cell is p4h.py (only its CONFIG block replaced) + harness/cc_block.py + a final cc_main() call. cc1 needs no block at all.
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TAIL = 'if __name__ == "__main__":\n    main()\n'

STAGES = {
    "cc1": dict(arms=["Bq", "B"], extra='sup_quant="4bit"', block=False),
    "cc2": dict(arms=None, extra='mode="t2", cc_variant="draw"', block=True),     # arms built from the strategy list
    "cc1q": dict(arms=["Bq"], extra='sup_quant="4bit"', block=False),            # director 2026-12-01: Bq only
    "cc2s": dict(arms=None, extra='mode="t2", cc_variant="draw"', block=True),   # director 2026-12-01: strategy source only (default strategies below)
    "cc3": dict(arms=["Bq", "Eq"], extra='mode="cc3"', block=True),
    "cc4": dict(arms=[], extra='mode="cc4", cc4_uid=1000, cc4_repeats=5', block=True),
}

def source(stage, model="Qwen/Qwen3-4B", repeat=0, limit=None, strategies=None, variant="draw", p4h_path=None):
    spec = STAGES[stage]
    with open(p4h_path or os.path.join(HERE, "p4h.py"), encoding="utf-8") as f:
        src = f.read()
    arms = spec["arms"]
    if stage in ("cc2", "cc2s"):
        strategies = strategies or (("source",) if stage == "cc2s" else ("free", "source"))
        arms = [f"{a}@{s}" for s in strategies for a in ("Bq", "Eq")]
    extra = spec["extra"].replace('cc_variant="draw"', f'cc_variant="{variant}"')
    config = (f'CONFIG = dict(\n    stage="{stage}",\n    agent_model="{model}",\n    repeat={repeat},\n'
              f'    arms={json.dumps(arms)},\n    limit_cases={limit},\n    {extra},\n)\n')
    src, n = re.subn(r"CONFIG = dict\(\n.*?\n\)\n", lambda m: config, src, count=1, flags=re.S)
    assert n == 1, "CONFIG block not found"
    if spec["block"]:
        assert src.endswith(TAIL), "unexpected tail of p4h.py"
        with open(os.path.join(HERE, "cc_block.py"), encoding="utf-8") as f:
            block = f.read()
        src = src[:-len(TAIL)] + "\n" + block.rstrip("\n") + "\n\n" + 'if __name__ == "__main__":\n    cc_main()\n'
    return src

def build(stage, model="Qwen/Qwen3-4B", repeat=0, limit=None, out_dir=None, py=None, **kw):
    src = source(stage, model, repeat, limit, **kw)
    nb = dict(cells=[dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src.splitlines(keepends=True))],
              metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, nbformat=4, nbformat_minor=4)
    out_dir = out_dir or os.path.join(HERE, "..", "kaggle")
    os.makedirs(out_dir, exist_ok=True)
    tag = "_smoke" if limit else ""
    path = os.path.join(out_dir, f"p4h_{stage}{tag}_{model.split('/')[-1]}_r{repeat}.ipynb")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    if py:
        with open(py, "w", encoding="utf-8", newline="\n") as f:
            f.write(src)
    return os.path.normpath(path)

if __name__ == "__main__":
    a = sys.argv[1:]
    stage = a[0]
    opt = {}
    i = 1
    while i < len(a):
        if a[i] == "--limit": opt["limit"] = int(a[i + 1])
        elif a[i] == "--out": opt["out_dir"] = a[i + 1]
        elif a[i] == "--py": opt["py"] = a[i + 1]
        elif a[i] == "--strategies": opt["strategies"] = tuple(a[i + 1].split(","))
        elif a[i] == "--variant": opt["variant"] = a[i + 1]
        else: raise SystemExit(f"unknown option {a[i]}")
        i += 2
    print(build(stage, **opt))
