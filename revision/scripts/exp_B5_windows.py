"""B5: Window-size sensitivity (20/12 and 45/25) on the 1,525-pair screened benchmark (R1 Minor 3)."""
import argparse, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, "/root/lmi_bench/baselines")
sys.path.insert(0, "/root/lmi_bench/revision/repair_screened_20261024")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

import train_runtime as tr
from site_train_preprocessing import TrainingSiteInputs

SETTINGS = ["warm", "blind_lncRNA", "blind_miRNA", "blind_both"]


class SimpleFold:
    def __init__(self, ident):
        plan = json.loads((tr.CODE / "EXPERIMENT_REPAIR_SCREENED_LOCK_20261024.json").read_text())
        self.unit = next(u for u in plan["A_units"] if u["id"] == ident)
        self.ident = ident
        self.path = tr.ROOT / "anchor_inputs" / ident
        self.data = {s: pd.read_csv(self.path / f"{s}.tsv", sep="\t") for s in ["train", "val"]}
        self.known = tr.pairset(pd.read_csv(self.path / "visible_known_base.tsv", sep="\t"))
        gate = json.loads((tr.ROOT / "anchor_execution_gate.json").read_text())
        g = next(u for u in gate["units"] if u["id"] == ident)
        self.input_hashes = g["input_hashes"]

    def fixed_sampler(self):
        negative = self.data["train"].query("label==0").copy()
        class FixedSampler:
            def __init__(self, *a, **kw): pass
            def sample(self, requested_ratio=1): return negative.copy()
        return FixedSampler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="/root/autodl-tmp/rev_outputs/B5_windows")
    args = ap.parse_args()

    torch.set_num_threads(1)
    out_dir = Path(args.out)
    (out_dir / "units").mkdir(parents=True, exist_ok=True)
    jobs = [(s, f) for s in SETTINGS for f in range(5)]
    my_jobs = [j for i, j in enumerate(jobs) if i % args.nshards == args.shard]

    import seaglmi2_run as m
    pre = TrainingSiteInputs(torch.device("cuda:0"))
    for setting, fold_idx in my_jobs:
        res_file = out_dir / "units" / f"{args.tag}__{setting}__fold{fold_idx}.json"
        if res_file.exists():
            continue
        t0 = time.monotonic()
        unit_id = f"{setting}/seed0/fold{fold_idx}"
        fold = SimpleFold(unit_id)
        d = pre.fit_anchor(fold)
        m.TrainNegSampler = fold.fixed_sampler()
        ns = SimpleNamespace(no_pairmap=False, no_biophys=False, no_global=False, no_attn=False,
                             no_agg=False, no_sites=False, deg_prior=False, nbr=False, expr=False, coop=False, neg_ratio=2)
        model, best_val, ep = m.train_one(fold.data, d, fold.known, d.device, ns, 7)
        val_score = m.predict(model, d, fold.data["val"])[0]
        th = tr.threshold(fold.data["val"].label, val_score)
        thr = float(th) if isinstance(th, (float, int)) else (np.inf if th == "+inf" else -np.inf)
        rows = []
        for rtag in ["1x", "10x"]:
            truth = pd.read_csv(tr.ROOT / "evaluation_truth" / unit_id / f"test_{rtag}.tsv", sep="\t")
            sc = np.asarray(m.predict(model, d, truth[["mirna_node", "ensg"]])[0]).ravel()
            y = truth.label.to_numpy()
            rows.append({
                "variant": args.tag, "setting": setting, "fold": fold_idx,
                "ratio": 10 if rtag == "10x" else 1, "best_val_auc": float(best_val),
                "epochs": int(ep), "seconds": round(time.monotonic() - t0, 2),
                "AUROC": float(roc_auc_score(y, sc)),
                "AP": float(average_precision_score(y, sc)),
                "MCC": float(matthews_corrcoef(y, sc >= thr)),
                "F1": float(f1_score(y, sc >= thr, zero_division=0)),
            })
        res_file.write_text(json.dumps(rows, indent=2))
        print(f"[B5] {args.tag} {setting} f{fold_idx}: val={best_val:.4f} test1x={rows[0]['AUROC']:.4f} ({rows[0]['seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
