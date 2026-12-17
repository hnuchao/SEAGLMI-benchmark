"""Assemble the staging tree for the expanded-tuning (ET) experiment on the 3060.

Layout (mirrors the old server layout under /home/houchao/bib_et):
  lmi_bench/baselines/*.py                       original baseline adapters (path-patched copies)
  lmi_bench/revision/hetgat_run_v2.py
  lmi_bench/revision/repair_screened_20261024/   locked training/prediction code (patched copies)
  third_party/{DeepLMI,SPGNN,HetGAT-LMI}/        official model files
  lmi_data/processed/benchmark_lt/nodes_*        node tables + sequences
  lmi_data/results/features/*.npz                frozen feature caches
  lmi_data/results/repair_screened_20261024/     anchor inputs, gate, ID-only evaluation queries (NO truth)
"""
import json
import shutil
from pathlib import Path

SCR = Path(r"C:\Users\30015\AppData\Local\Temp\claude\s\784268133318\scratchpad\et_stage")
BASE = SCR / "tmp_base"
ABC = Path(r"C:\Users\30015\Documents\Codex\2026-10-22\seaglmi-lncrna-mirna-ieee-jbhi-1\outputs\server_backup\repair_ABC1_complete_20261025T090434Z_e693cfffcf")
OUT = SCR / "bib_et"
HOME = "/home/houchao/bib_et"
if OUT.exists():
    shutil.rmtree(OUT)

REPL = [
    ("/root/autodl-tmp/lmi_data", f"{HOME}/lmi_data"),
    ("/root/lmi_bench", f"{HOME}/lmi_bench"),
    ("/root/baselines", f"{HOME}/third_party"),
]


def patched_copy(src, dst, extra=()):
    t = Path(src).read_text(encoding="utf-8")
    for a, b in list(REPL) + list(extra):
        t = t.replace(a, b)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(t, encoding="utf-8", newline="\n")


# data
for f in ("nodes_lncRNA.fa", "nodes_lncRNA.tsv", "nodes_miRNA.fa", "nodes_miRNA.tsv"):
    d = OUT / "lmi_data/processed/benchmark_lt" / f
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BASE / "data/processed/benchmark_lt" / f, d)
fd = OUT / "lmi_data/results/features"
fd.mkdir(parents=True, exist_ok=True)
for p in (BASE / "data/results/features").glob("*"):
    shutil.copyfile(p, fd / p.name)
for m in ("DeepLMI", "SPGNN", "HetGAT-LMI"):
    for p in (BASE / "third_party/baselines" / m).glob("*.py"):
        d = OUT / "third_party" / m / p.name
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, d)

# anchor inputs, gate, queries (no truth)
R = OUT / "lmi_data/results/repair_screened_20261024"
shutil.copytree(ABC / "results/anchor_inputs", R / "anchor_inputs")
shutil.copytree(ABC / "results/evaluation_queries", R / "evaluation_queries")
for f in ("anchor_execution_gate.json", "A_all_inner_locked_gate.json"):
    shutil.copyfile(ABC / "results" / f, R / f)

# code
for p in (ABC / "original_source/baselines").glob("*.py"):
    patched_copy(p, OUT / "lmi_bench/baselines" / p.name)
patched_copy(ABC / "original_source/revision/hetgat_run_v2.py", OUT / "lmi_bench/revision/hetgat_run_v2.py")
CODE = OUT / "lmi_bench/revision/repair_screened_20261024"
CODE.mkdir(parents=True, exist_ok=True)
for p in (ABC / "code").glob("*"):
    if p.is_file() and p.suffix in (".py", ".json"):
        if p.suffix == ".py":
            patched_copy(p, CODE / p.name)
        else:
            shutil.copyfile(p, CODE / p.name)  # frozen plan must stay byte-identical (hash check)

# expanded grid (pre-specified; superset of the locked 6-point grid)
lock = json.loads((ABC / "code/EXPERIMENT_REPAIR_SCREENED_LOCK_20261024.json").read_text(encoding="utf-8"))
et = {}
for m, g in lock["finite_grids"].items():
    base_lr, base_wd = g["default_lr"], g["default_wd"]
    lrs = [(f"lr{i}", base_lr * k) for i, k in enumerate((0.1, 1 / 3, 1.0, 3.0, 10.0))]
    wds = [(f"wd{j}", w) for j, w in enumerate((0.0, 1e-5, 1e-4, 1e-3))]
    grid = [{"id": f"{a}_{b}", "lr": lr, "wd": wd} for a, lr in lrs for b, wd in wds]
    # locked points must be inside the expanded grid
    for c in g["grid"]:
        assert any(abs(c["lr"] / e["lr"] - 1) < 1e-6 and abs(c["wd"] - e["wd"]) < 1e-12 for e in grid), (m, c)
    et[m] = {"grid": grid, "default_lr": base_lr, "default_wd": base_wd,
             "selection": g["selection"]}
(CODE / "ET_GRID.json").write_text(json.dumps(et, indent=1), encoding="utf-8")

# patch trainers / predictor
def patch_file(path, pairs):
    t = path.read_text(encoding="utf-8")
    for a, b in pairs:
        assert t.count(a) == 1, (path.name, a)
        t = t.replace(a, b)
    path.write_text(t, encoding="utf-8", newline="\n")

ET_LOAD = "json.loads((CODE/'ET_GRID.json').read_text())"
patch_file(CODE / "train_graph_grid.py", [
    ("grid=fold.plan['finite_grids'][a.method];base=ROOT/'A_training'/a.method/a.unit",
     f"grid={ET_LOAD}[a.method];base=ROOT/'A_training_ET'/a.method/a.unit"),
])
patch_file(CODE / "train_torch_adapter_v2.py", [
    ("base=ROOT/'A_training'/a.method/a.unit", "base=ROOT/'A_training_ET'/a.method/a.unit"),
    ("grid=fold.plan['finite_grids'].get(a.method)", f"grid={ET_LOAD}.get(a.method)"),
])
patch_file(CODE / "predict_selected_v2.py", [
    ("if phase=='A':return ROOT/'A_training'/method/unit", "if phase=='A':return ROOT/'A_training_ET'/method/unit"),
    ("out=ROOT/'locked_predictions'/a.phase", "out=ROOT/'ET_predictions'/a.phase"),
])
print("staged:", sum(1 for _ in OUT.rglob("*") if _.is_file()), "files")
import subprocess
bad = [str(p) for p in OUT.rglob("*.py") if "/root/" in p.read_text(encoding="utf-8", errors="ignore")]
print("files still mentioning /root/:", [Path(b).name for b in bad])
