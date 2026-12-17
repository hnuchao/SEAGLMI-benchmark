"""Orchestrator for the expanded-tuning (ET) run on the 3060.

For every (method, setting, fold) unit: 1) train the 20-candidate grid and lock inner selection,
2) restore the selected checkpoint and write ID-only predictions for the outer queries.
Outer truth is never present on this machine.  Progress is appended to logs/jobs.jsonl.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOME = Path("/home/houchao/bib_et")
CODE = HOME / "lmi_bench/revision/repair_screened_20261024"
PY = "/home/houchao/miniforge3/envs/kinase_flip/bin/python"
LOGS = HOME / "logs"
LOGS.mkdir(exist_ok=True)
ENV = dict(os.environ, PYTHONPATH=str(HOME / "stubs"), LMI_DATA=str(HOME / "lmi_data"),
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
N_WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
SETTINGS = ["warm", "blind_miRNA", "blind_lncRNA", "blind_both"]
FOLDS = range(5)


def trainer(method):
    return "train_graph_grid.py" if method in ("deeplmi", "spgnn") else "train_torch_adapter_v2.py"


def log(rec):
    rec["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOGS / "jobs.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def run(cmd, logfile):
    with open(logfile, "ab") as fh:
        return subprocess.run(cmd, cwd=CODE, env=ENV, stdout=fh, stderr=subprocess.STDOUT).returncode


def job(spec):
    method, setting, fold = spec
    unit = f"{setting}/seed0/fold{fold}"
    tag = f"{method}__{setting}__fold{fold}"
    lf = LOGS / f"{tag}.log"
    done = HOME / "lmi_data/results/repair_screened_20261024/ET_predictions/A" / method / unit / "prediction_receipt.json"
    if done.exists():
        log({"job": tag, "status": "skip_done"})
        return
    t0 = time.time()
    for attempt in (1, 2):
        rc = run([PY, trainer(method), *( ["--method", method] ), "--unit", unit], lf)
        if rc == 0:
            break
        log({"job": tag, "status": f"train_fail_attempt{attempt}", "rc": rc})
    else:
        return
    t1 = time.time()
    for attempt in (1, 2):
        rc = run([PY, "predict_selected_v2.py", "--phase", "A", "--method", method, "--unit", unit], lf)
        if rc == 0:
            break
        log({"job": tag, "status": f"predict_fail_attempt{attempt}", "rc": rc})
    else:
        return
    log({"job": tag, "status": "done", "train_s": round(t1 - t0), "predict_s": round(time.time() - t1)})


def main():
    order = []
    for method in ("deeplmi", "spgnn"):
        order += [(method, s, f) for s in SETTINGS for f in FOLDS]
    order += [("hetgat_lmi_v2", s, f) for s in SETTINGS for f in FOLDS]
    log({"status": "start", "n_jobs": len(order), "workers": N_WORKERS})
    with ThreadPoolExecutor(N_WORKERS) as ex:
        list(ex.map(job, order))
    log({"status": "all_finished"})


if __name__ == "__main__":
    main()
