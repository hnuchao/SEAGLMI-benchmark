"""Fast Fig 4c: SiteGBDT permutation importance on screened benchmark (OMP_NUM_THREADS=1, 8 workers)."""
import json, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, "/root/lmi_bench/baselines")
sys.path.insert(0, "/root/lmi_bench/revision/repair_screened_20261024")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import train_runtime as tr
import simple_baselines as sb
from site_train_preprocessing import TrainingSiteInputs
from site_utils import AGG_COLS, pair_matrix

SETTINGS = ["warm", "blind_lncRNA", "blind_miRNA", "blind_both"]


class SimpleFold:
    def __init__(self, ident):
        plan = json.loads((tr.CODE / "EXPERIMENT_REPAIR_SCREENED_LOCK_20261024.json").read_text())
        self.unit = next(u for u in plan["A_units"] if u["id"] == ident)
        self.ident = ident
        self.path = tr.ROOT / "anchor_inputs" / ident
        self.data = {s: pd.read_csv(self.path / f"{s}.tsv", sep="\t") for s in ["train", "val"]}
        gate = json.loads((tr.ROOT / "anchor_execution_gate.json").read_text())
        g = next(u for u in gate["units"] if u["id"] == ident)
        self.input_hashes = g["input_hashes"]


def run_protocol_setting(args):
    protocol, setting, n_repeats = args
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    pre = TrainingSiteInputs(torch.device("cpu"))
    def gc(s): return (s.upper().count("G") + s.upper().count("C")) / max(len(s), 1)
    base_names = list(AGG_COLS) + ["miRNA_GC", "seed_GC", "miRNA_len", "lncRNA_GC"]
    ctx_names = [
        "deg_lnc", "deg_mi",
        "nbr_lnc_has_partners", "nbr_lnc_same_seed_any", "nbr_lnc_same_seed_logcnt", "nbr_lnc_max_seed_id",
        "nbr_mi_has_partners", "nbr_mi_max_kmer_sim", "nbr_mi_mean_kmer_sim",
        "expr_lnc_mean", "expr_lnc_frac", "expr_mi_mean", "expr_lnc_miss", "expr_mi_miss",
    ]
    feat_names = base_names + (ctx_names if protocol == "standard" else [])
    rng = np.random.default_rng(42 + hash((protocol, setting)) % 10000)
    rows = []

    for fold_idx in range(5):
        unit_id = f"{setting}{'_u' if protocol == 'standard' else ''}/seed0/fold{fold_idx}"
        fold = SimpleFold(unit_id)
        d = pre.fit_anchor(fold)
        with open(tr.ROOT / "A_training/sitegbdt" / unit_id / "checkpoint.pkl", "rb") as f:
            model = pickle.load(f)

        def build_X(df):
            b = pair_matrix(df, d.agg_idx, d.len, d.agg_def)
            e = np.array([[gc(sb.MSEQ[m]), gc(sb.MSEQ[m][1:8]), len(sb.MSEQ[m]), gc(sb.LSEQ[l])]
                          for m, l in zip(df.mirna_node, df.ensg)], dtype=np.float32)
            x = np.concatenate([b, e], 1)
            if protocol == "standard":
                c = np.concatenate([d.degrees(df, False), d.nbr_feats(df, False), d.expr_feats(df)], 1)
                x = np.concatenate([x, c], 1)
            return x

        for eval_split in ["val", "test_1x"]:
            edf = fold.data["val"] if eval_split == "val" else pd.read_csv(tr.ROOT / "evaluation_truth" / unit_id / "test_1x.tsv", sep="\t")
            X = build_X(edf)
            y = edf.label.to_numpy()
            base_auc = float(roc_auc_score(y, model.predict_proba(X)[:, 1]))
            for j, fname in enumerate(feat_names):
                drops = []
                orig_col = X[:, j].copy()
                for _ in range(n_repeats):
                    X[:, j] = rng.permutation(orig_col)
                    drops.append(base_auc - float(roc_auc_score(y, model.predict_proba(X)[:, 1])))
                X[:, j] = orig_col
                rows.append({
                    "protocol": protocol, "eval_split": eval_split, "setting": setting,
                    "fold": fold_idx, "feature": fname, "base_auc": base_auc,
                    "auroc_drop_mean": float(np.mean(drops)), "auroc_drop_std": float(np.std(drops, ddof=1)),
                })
    return rows


def main():
    t0 = time.monotonic()
    out_dir = Path("/root/autodl-tmp/rev_outputs/M6_interp")
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(p, s, 20) for p in ["strict", "standard"] for s in SETTINGS]
    all_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(run_protocol_setting, tasks):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "M6_fig4c_gbdt_perm_by_fold.tsv", sep="\t", index=False)
    summ_all = (
        df.groupby(["protocol", "eval_split", "feature"], sort=False)["auroc_drop_mean"]
        .agg(["mean", "std"]).reset_index()
        .sort_values(["protocol", "eval_split", "mean"], ascending=[True, True, False])
    )
    summ_all.to_csv(out_dir / "M6_fig4c_gbdt_perm_summary.tsv", sep="\t", index=False)
    summ_set = (
        df.groupby(["protocol", "eval_split", "setting", "feature"], sort=False)["auroc_drop_mean"]
        .agg(["mean", "std"]).reset_index()
    )
    summ_set.to_csv(out_dir / "M6_fig4c_gbdt_perm_by_setting.tsv", sep="\t", index=False)
    print(f"[M6 Fig4c FAST] DONE in {time.monotonic()-t0:.1f}s ({len(df)} rows)")
    print("--- Top 10 strict (val) ---")
    print(summ_all[(summ_all["protocol"] == "strict") & (summ_all["eval_split"] == "val")].head(10).to_string(index=False))
    print("--- Top 10 strict (test_1x) ---")
    print(summ_all[(summ_all["protocol"] == "strict") & (summ_all["eval_split"] == "test_1x")].head(10).to_string(index=False))
    print("--- Top 10 standard (val) ---")
    print(summ_all[(summ_all["protocol"] == "standard") & (summ_all["eval_split"] == "val")].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
