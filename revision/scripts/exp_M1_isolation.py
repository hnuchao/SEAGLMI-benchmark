"""M1: Cross-protocol 2x2 isolation experiment (R3 Major 1).
Zero retraining: restores locked A_training checkpoints and evaluates each trained model
on BOTH its own protocol's test set (sanity check against locked metrics) AND the
opposite protocol's test set (std_train -> strict_test, strict_train -> std_test).
"""
import argparse, json, os, sys, time, types
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, "/root/lmi_bench/baselines")
sys.path.insert(0, "/root/lmi_bench/revision/repair_screened_20261024")
# Stub ViennaRNA & gensim modules (not called when cached .npz features exist)
sys.modules.setdefault("RNA", types.ModuleType("RNA"))
if "gensim" not in sys.modules:
    _g = types.ModuleType("gensim")
    _gm = types.ModuleType("gensim.models")
    _gmd = types.ModuleType("gensim.models.doc2vec")
    _gmd.Doc2Vec = object
    _gmd.TaggedDocument = object
    _gm.doc2vec = _gmd
    _g.models = _gm
    sys.modules["gensim"] = _g
    sys.modules["gensim.models"] = _gm
    sys.modules["gensim.models.doc2vec"] = _gmd

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)

# PyTorch 2.6+ and NumPy 2.x compatibility for loading historical checkpoints
_orig_torch_load = torch.load
def _compat_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _compat_torch_load

_orig_np_load = np.load
def _compat_np_load(*args, **kwargs):
    kwargs.setdefault("allow_pickle", True)
    return _orig_np_load(*args, **kwargs)
np.load = _compat_np_load

import train_runtime as tr
import predict_selected as ps

SETTINGS = ["warm", "blind_lncRNA", "blind_miRNA", "blind_both"]
DEFAULT_METHODS = [
    "seaglmi", "sitegbdt", "pairfeat_gbdt", "seed_sites",
    "deeplmi", "spgnn", "hetgat_lmi_v2", "mpgk_lmi", "tec_lncmir",
    "slnpm_correct", "ndalma", "kmer_lr", "degree_prior",
]


class SimpleFold:
    """Lightweight read-only fold loader matching train_runtime.Fold attributes without audit hook."""
    def __init__(self, ident):
        plan = json.loads((tr.CODE / "EXPERIMENT_REPAIR_SCREENED_LOCK_20261024.json").read_text())
        self.unit = next(u for u in plan["A_units"] if u["id"] == ident)
        self.ident = ident
        self.path = tr.ROOT / "anchor_inputs" / ident
        self.data = {s: pd.read_csv(self.path / f"{s}.tsv", sep="\t") for s in ["train", "val"]}
        gate = json.loads((tr.ROOT / "anchor_execution_gate.json").read_text())
        g = next(u for u in gate["units"] if u["id"] == ident)
        self.input_hashes = g["input_hashes"]


def eval_metrics(y, score, th):
    if isinstance(th, (float, int)):
        threshold = float(th)
    else:
        threshold = np.inf if th == "+inf" else -np.inf
    binary = score >= threshold
    return {
        "AUROC": float(roc_auc_score(y, score)),
        "AP": float(average_precision_score(y, score)),
        "MCC": float(matthews_corrcoef(y, binary)),
        "precision": float(precision_score(y, binary, zero_division=0)),
        "recall": float(recall_score(y, binary, zero_division=0)),
        "F1": float(f1_score(y, binary, zero_division=0)),
    }


def resolve_checkpoint(method, unit_id):
    base = tr.ROOT / "A_training" / method / unit_id
    selected = json.loads((base / "selected.json").read_text())
    if "candidate_id" in selected:
        cbase = base / "candidates" / selected["candidate_id"]
        record = json.loads((cbase / "candidate.json").read_text())
    else:
        cbase = base
        record = selected
    ckpts = [p for p in cbase.glob("checkpoint.*") if p.suffix in [".pt", ".pkl", ".npz"]]
    if not ckpts:
        ckpts = [cbase / "rule.json"]
    assert len(ckpts) == 1, f"Expected 1 checkpoint in {cbase}, found {ckpts}"
    return selected, cbase, record, ckpts[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    ap.add_argument("--out", default="/root/autodl-tmp/rev_outputs/M1_isolation")
    ap.add_argument("--ratios", default="1x,10x")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        files = sorted(out_dir.glob("by_fold_*.tsv"))
        full = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
        full.to_csv(out_dir / "M1_isolation_by_fold.tsv", sep="\t", index=False)
        metrics = ["AUROC", "AP", "MCC", "F1"]
        summary = (
            full.groupby(["method", "ratio", "setting", "train_protocol", "test_protocol", "condition"], sort=True)[metrics]
            .agg(["mean", "std"])
            .reset_index()
        )
        summary.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in summary.columns]
        summary.to_csv(out_dir / "M1_isolation_summary.tsv", sep="\t", index=False)
        print(f"[M1] MERGED {len(files)} methods ({len(full)} rows) -> {out_dir / 'M1_isolation_summary.tsv'}", flush=True)
        return
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    ratios = [r.strip() for r in args.ratios.split(",") if r.strip()]

    # Load reference locked metrics for sanity checking
    ref_df = pd.read_csv(tr.ROOT / "evaluation/A/metrics_by_fold.tsv", sep="\t")
    ref_map = {
        (r.method, r.unit, r.split): r.AUROC
        for r in ref_df.itertuples(index=False)
    }

    all_rows = []
    errors = []
    for method in methods:
        t0 = time.monotonic()
        m_rows = []
        out_m = out_dir / f"by_fold_{method}.tsv"
        if out_m.exists():
            print(f"[M1] Skipping {method} (cached {out_m})", flush=True)
            all_rows.append(pd.read_csv(out_m, sep="\t"))
            continue

        try:
            for setting in SETTINGS:
                for fold_idx in range(5):
                    unit_strict = f"{setting}/seed0/fold{fold_idx}"
                    unit_std = f"{setting}_u/seed0/fold{fold_idx}"
                    for train_proto, train_unit in [("strict", unit_strict), ("standard", unit_std)]:
                        selected, cbase, record, ckpt = resolve_checkpoint(method, train_unit)
                        fold_obj = SimpleFold(train_unit)
                        predict = ps.build_predictor(method, fold_obj, cbase, record, ckpt)

                        # Verify validation AUROC matches locked receipt
                        val_pred = np.asarray(predict(fold_obj.data["val"])).ravel()
                        val_auc = float(roc_auc_score(fold_obj.data["val"].label, val_pred))
                        val_diff = abs(val_auc - record["best_inner_auc"])
                        if val_diff > 1e-4:
                            print(f"[WARN] {method} {train_unit} val_auc diff={val_diff:.6f} ({val_auc:.6f} vs {record['best_inner_auc']:.6f})", flush=True)

                        th = selected.get("threshold_youden_inner", record.get("threshold_youden_inner", 0.5))
                        for test_proto, test_unit in [("strict", unit_strict), ("standard", unit_std)]:
                            for rtag in ratios:
                                split_name = f"test_{rtag}"
                                truth = pd.read_csv(tr.ROOT / "evaluation_truth" / test_unit / f"{split_name}.tsv", sep="\t")
                                qdf = truth[["mirna_node", "ensg"]]
                                scores = np.asarray(predict(qdf)).ravel()
                                assert len(scores) == len(truth) and np.isfinite(scores).all()
                                y = truth.label.to_numpy()
                                met = eval_metrics(y, scores, th)
                                sanity_diff = np.nan
                                if train_proto == test_proto:
                                    ref_auc = ref_map.get((method, train_unit, split_name), np.nan)
                                    sanity_diff = abs(met["AUROC"] - ref_auc)
                                m_rows.append({
                                    "method": method,
                                    "setting": setting,
                                    "fold": fold_idx,
                                    "train_protocol": train_proto,
                                    "test_protocol": test_proto,
                                    "condition": f"{train_proto}_train__{test_proto}_test",
                                    "ratio": 10 if rtag == "10x" else 1,
                                    "split": split_name,
                                    "n_pos": int(y.sum()),
                                    "n_neg": int((y == 0).sum()),
                                    "val_auc_diff": val_diff,
                                    "sanity_auroc_diff": sanity_diff,
                                    **met,
                                })
            df_m = pd.DataFrame(m_rows)
            df_m.to_csv(out_m, sep="\t", index=False)
            max_san = df_m["sanity_auroc_diff"].dropna().max()
            print(f"[M1] Done {method}: {len(df_m)} rows in {time.monotonic()-t0:.1f}s | max same-proto AUROC diff={max_san:.2e}", flush=True)
            all_rows.append(df_m)
        except Exception as e:
            import traceback
            print(f"[M1][ERROR] {method} failed: {e}", flush=True)
            traceback.print_exc()
            errors.append({"method": method, "error": str(e)})
    if errors:
        (out_dir / "M1_errors.json").write_text(json.dumps(errors, indent=2))

    full = pd.concat(all_rows, ignore_index=True)
    full.to_csv(out_dir / "M1_isolation_by_fold.tsv", sep="\t", index=False)

    metrics = ["AUROC", "AP", "MCC", "F1"]
    summary = (
        full.groupby(["method", "ratio", "setting", "train_protocol", "test_protocol", "condition"], sort=True)[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in summary.columns]
    summary.to_csv(out_dir / "M1_isolation_summary.tsv", sep="\t", index=False)
    print(f"[M1] ALL COMPLETE -> {out_dir / 'M1_isolation_summary.tsv'}", flush=True)


if __name__ == "__main__":
    main()
