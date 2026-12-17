"""M3: SEAGLMI component ablations on the 1,525-pair screened benchmark (R1 Major 5).
Also supports K_MAX sensitivity (S3: K=12, K=48) via SEAGLMI_KMAX env var,
and non-canonical sites (O1) via SEAGLMI_NC=1 env var.
"""
import argparse, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, "/root/lmi_bench/baselines")
sys.path.insert(0, "/root/lmi_bench/revision/repair_screened_20261024")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)

import train_runtime as tr
import sea_deterministic_pool_20261025 as sea_pool
from site_train_preprocessing import TrainingSiteInputs

SETTINGS = ["warm", "blind_lncRNA", "blind_miRNA", "blind_both"]

VARIANTS = {
    "no_pairmap":  dict(no_pairmap=True,  no_biophys=False, no_global=False, no_attn=False, no_agg=False, no_sites=False),
    "no_biophys":  dict(no_pairmap=False, no_biophys=True,  no_global=False, no_attn=False, no_agg=False, no_sites=False),
    "no_global":   dict(no_pairmap=False, no_biophys=False, no_global=True,  no_attn=False, no_agg=False, no_sites=False),
    "no_attn":     dict(no_pairmap=False, no_biophys=False, no_global=False, no_attn=True,  no_agg=False, no_sites=False),
    "no_agg":      dict(no_pairmap=False, no_biophys=False, no_global=False, no_attn=False, no_agg=True,  no_sites=False),
    "global_only": dict(no_pairmap=False, no_biophys=False, no_global=False, no_attn=False, no_agg=True,  no_sites=True),
    "full_ref":    dict(no_pairmap=False, no_biophys=False, no_global=False, no_attn=False, no_agg=False, no_sites=False),
}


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


def eval_metrics(y, score, th):
    threshold = float(th) if isinstance(th, (float, int)) else (np.inf if th == "+inf" else -np.inf)
    binary = score >= threshold
    return {
        "AUROC": float(roc_auc_score(y, score)),
        "AP": float(average_precision_score(y, score)),
        "MCC": float(matthews_corrcoef(y, binary)),
        "precision": float(precision_score(y, binary, zero_division=0)),
        "recall": float(recall_score(y, binary, zero_division=0)),
        "F1": float(f1_score(y, binary, zero_division=0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="no_pairmap,no_biophys,no_global,no_attn,no_agg,global_only")
    ap.add_argument("--settings", default=",".join(SETTINGS))
    ap.add_argument("--tag-prefix", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="/root/autodl-tmp/rev_outputs/M3_ablation")
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sea_pool.install()

    out_dir = Path(args.out)
    (out_dir / "units").mkdir(parents=True, exist_ok=True)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    settings = [s.strip() for s in args.settings.split(",") if s.strip()]

    jobs = [(v, s, f) for v in variants for s in settings for f in range(5)]
    my_jobs = [j for i, j in enumerate(jobs) if i % args.nshards == args.shard]
    print(f"[M3] shard {args.shard}/{args.nshards}: {len(my_jobs)}/{len(jobs)} jobs (K_MAX={os.environ.get('SEAGLMI_KMAX','24')})", flush=True)

    import seaglmi2_run as m
    pre = TrainingSiteInputs(torch.device("cuda:0"))

    for (vname, setting, fold_idx) in my_jobs:
        full_vname = f"{args.tag_prefix}{vname}"
        res_file = out_dir / "units" / f"{full_vname}__{setting}__fold{fold_idx}.json"
        if res_file.exists():
            continue
        t0 = time.monotonic()
        unit_id = f"{setting}/seed0/fold{fold_idx}"
        fold = SimpleFold(unit_id)
        d = pre.fit_anchor(fold)
        m.TrainNegSampler = fold.fixed_sampler()
        flags = dict(VARIANTS[vname], deg_prior=False, nbr=False, expr=False, coop=False, neg_ratio=2)
        args_ns = SimpleNamespace(**flags)
        model, best_val, epochs = m.train_one(fold.data, d, fold.known, d.device, args_ns, 7)
        val_score = m.predict(model, d, fold.data["val"])[0]
        th = tr.threshold(fold.data["val"].label, val_score)
        n_params = sum(p.numel() for p in model.parameters())

        rows = []
        for rtag in ["1x", "10x"]:
            truth = pd.read_csv(tr.ROOT / "evaluation_truth" / unit_id / f"test_{rtag}.tsv", sep="\t")
            scores = np.asarray(m.predict(model, d, truth[["mirna_node", "ensg"]])[0]).ravel()
            met = eval_metrics(truth.label.to_numpy(), scores, th)
            rows.append({
                "variant": full_vname,
                "setting": setting,
                "fold": fold_idx,
                "ratio": 10 if rtag == "10x" else 1,
                "best_val_auc": float(best_val),
                "epochs_run": int(epochs),
                "n_params": int(n_params),
                "seconds": round(time.monotonic() - t0, 2),
                **met,
            })
        res_file.write_text(json.dumps(rows, indent=2))
        print(f"[M3] {full_vname} {setting} f{fold_idx}: val={best_val:.4f} test1x={rows[0]['AUROC']:.4f} ({rows[0]['seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
