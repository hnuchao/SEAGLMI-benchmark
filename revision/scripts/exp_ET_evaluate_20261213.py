"""Evaluate the expanded-tuning (ET) predictions against the locked baseline metrics.

Usage: python exp_ET_evaluate_20261213.py <pulled_dir> <out_dir>
  <pulled_dir> contains  ET_predictions/A/<method>/<setting>/seed0/fold<k>/{test_1x,test_10x}.tsv
                          A_training_ET/<method>/<setting>/seed0/fold<k>/{selected.json,candidates/*/candidate.json}
Truth and the locked per-fold metrics are read from the local ABC1 server backup (read-only).
Applies the pre-registered rule in PREREGISTRATION.md (delta < 0.03 and mean < 0.60 for every
method x setting -> "supports").
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ABC = Path(r"C:\Users\30015\Documents\Codex\2026-10-22\seaglmi-lncrna-mirna-ieee-jbhi-1\outputs\server_backup\repair_ABC1_complete_20261025T090434Z_e693cfffcf\results")
pulled, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
locked = pd.read_csv(ABC / "evaluation/A/metrics_by_fold.tsv", sep="\t")
locked = locked[(locked.protocol == "strict") & locked.method.isin(["deeplmi", "spgnn", "hetgat_lmi_v2"])]

rows, sel = [], []
for pdir in sorted((pulled / "ET_predictions/A").glob("*/*/seed0/fold*")):
    method, setting, fold = pdir.parents[2].name, pdir.parents[1].name, int(pdir.name[4:])
    unit = f"{setting}/seed0/fold{fold}"
    if not (pdir / "prediction_receipt.json").exists():
        continue
    for ratio, fn in ((1, "test_1x.tsv"), (10, "test_10x.tsv")):
        d = pd.read_csv(pdir / fn, sep="\t", float_precision="round_trip")
        t = pd.read_csv(ABC / "evaluation_truth" / setting / "seed0" / f"fold{fold}" / fn, sep="\t")
        assert d[["mirna_node", "ensg"]].equals(t[["mirna_node", "ensg"]])
        y, s = t.label.to_numpy(), d.score.to_numpy()
        rows.append(dict(method=method, setting=setting, fold=fold, ratio=ratio, AUROC_ET=roc_auc_score(y, s),
                         AP_ET=average_precision_score(y, s)))
    tr = pulled / "A_training_ET" / method / setting / "seed0" / f"fold{fold}"
    s = json.loads((tr / "selected.json").read_text())
    cands = [json.loads(p.read_text()) for p in sorted((tr / "candidates").glob("*/candidate.json"))]
    aucs = [c["best_inner_auc"] for c in cands]
    chosen = next(c for c in cands if c["candidate"]["id"] == s["candidate_id"])
    sel.append(dict(method=method, setting=setting, fold=fold, selected=s["candidate_id"], lr=chosen["candidate"]["lr"],
                    wd=chosen["candidate"]["wd"], inner_auc_selected=chosen["best_inner_auc"], inner_auc_grid_min=min(aucs),
                    inner_auc_grid_median=float(np.median(aucs)), inner_auc_grid_max=max(aucs), n_candidates=len(cands)))
et = pd.DataFrame(rows)
sel = pd.DataFrame(sel)
m = et.merge(locked[["method", "setting", "fold", "ratio", "AUROC", "AP"]].rename(columns={"AUROC": "AUROC_locked", "AP": "AP_locked"}),
             on=["method", "setting", "fold", "ratio"], how="left")
assert m.AUROC_locked.notna().all()
m.to_csv(out / "ET_metrics_by_fold.tsv", sep="\t", index=False)
sel.to_csv(out / "ET_selected_candidates_by_fold.tsv", sep="\t", index=False)

g = m.groupby(["method", "setting", "ratio"])
summ = g.agg(n_folds=("fold", "nunique"), AUROC_locked=("AUROC_locked", "mean"), AUROC_locked_sd=("AUROC_locked", "std"),
             AUROC_ET=("AUROC_ET", "mean"), AUROC_ET_sd=("AUROC_ET", "std"),
             AP_locked=("AP_locked", "mean"), AP_ET=("AP_ET", "mean")).reset_index()
summ["delta_AUROC"] = summ.AUROC_ET - summ.AUROC_locked
summ["delta_AP"] = summ.AP_ET - summ.AP_locked
summ.to_csv(out / "ET_summary.tsv", sep="\t", index=False)

p1 = summ[(summ.ratio == 1)]
complete = (p1.n_folds == 5).all() and len(p1) == 12
exceeds = p1[(p1.delta_AUROC >= 0.03) | (p1.AUROC_ET >= 0.60)]
verdict = {
    "units_evaluated": int(m[["method", "setting", "fold"]].drop_duplicates().shape[0]),
    "complete_12_method_setting_cells": bool(complete),
    "max_delta_AUROC_1to1": float(p1.delta_AUROC.max()),
    "max_AUROC_ET_1to1": float(p1.AUROC_ET.max()),
    "cells_violating_rule": exceeds[["method", "setting", "AUROC_locked", "AUROC_ET", "delta_AUROC"]].round(4).to_dict("records"),
    "verdict": ("INCOMPLETE" if not complete else ("SUPPORTS_MANUSCRIPT" if exceeds.empty else "DOES_NOT_SUPPORT")),
}
(out / "ET_verdict.json").write_text(json.dumps(verdict, indent=1))
pd.set_option("display.width", 200)
print(p1.round(4).to_string(index=False))
print(json.dumps(verdict, indent=1))
