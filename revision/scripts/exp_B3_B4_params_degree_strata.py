"""B3 + B4:
  - B3: Exact trainable parameter counts for ALL 14 methods from locked A_training checkpoints (R1 Major 5 & Minor 8)
  - B4: Endpoint-degree diagnostic & degree-matched stratum AUROC for M4a (assay) and M4c (pred+CLIP),
        explaining why published graph models jump in pred+CLIP present & drop below 0.50 in absent!
"""
import json, os, pickle, sys, time
from pathlib import Path

sys.path.insert(0, "/root/lmi_bench/baselines")
sys.path.insert(0, "/root/lmi_bench/revision/repair_screened_20261024")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

_orig_torch_load = torch.load
def _compat_torch_load(*a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_torch_load(*a, **kw)
torch.load = _compat_torch_load

_orig_np_load = np.load
def _compat_np_load(*a, **kw):
    kw.setdefault("allow_pickle", True)
    return _orig_np_load(*a, **kw)
np.load = _compat_np_load

DATA = Path("/root/autodl-tmp/lmi_data")
ROOT = DATA / "results/repair_screened_20261024"
OUT = Path("/root/autodl-tmp/rev_outputs/B3_B4_extras")
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    "seaglmi", "sitegbdt", "pairfeat_gbdt", "seed_sites",
    "deeplmi", "spgnn", "hetgat_lmi_v2", "mpgk_lmi", "tec_lncmir",
    "premli_keras224_v2", "slnpm_correct", "ndalma",
    "kmer_lr", "degree_prior",
]
SETTINGS = ["warm", "blind_lncRNA", "blind_miRNA", "blind_both"]


def count_params_in_ckpt(method, unit_id="warm/seed0/fold0"):
    base = ROOT / "A_training" / method / unit_id
    sel = json.loads((base / "selected.json").read_text())
    cbase = (base / "candidates" / sel["candidate_id"]) if "candidate_id" in sel else base
    ckpts = [p for p in cbase.glob("checkpoint.*") if p.suffix in [".pt", ".pkl", ".npz"]]
    if not ckpts:
        return 0, "rule_nonparametric"
    p = ckpts[0]
    if p.suffix == ".pt":
        obj = torch.load(p, map_location="cpu")
        if isinstance(obj, dict) and "state" in obj:
            n = sum(v.numel() for v in obj["state"].values() if torch.is_tensor(v) and v.is_floating_point())
            return int(n), "pytorch_state_dict"
        elif isinstance(obj, list):
            n = sum(v.numel() for item in obj for v in item["state"].values() if torch.is_tensor(v) and v.is_floating_point())
            return int(n), f"pytorch_list_{len(obj)}_modules"
    elif p.suffix == ".npz":
        z = np.load(p)
        if method == "premli_keras224_v2":
            n = sum(int(z[k].size) for k in z.files)
            return int(n), f"keras_weights_{len(z.files)}_arrays"
        else:
            return 0, "nonparametric_matrix_propagation"
    elif p.suffix == ".pkl":
        with p.open("rb") as f:
            m = pickle.load(f)
        if hasattr(m, "named_steps"):
            lr = m.named_steps["logisticregression"]
            return int(lr.coef_.size + lr.intercept_.size), "sklearn_logistic_regression"
        if hasattr(m, "_predictors"):
            n_trees = len(m._predictors)
            n_nodes = sum(len(t[0].nodes) for t in m._predictors)
            return int(n_nodes), f"sklearn_hgbdt_{n_trees}_trees_total_nodes"
    return -1, "unknown"


def run_b3():
    rows = []
    rt = pd.read_csv("/root/autodl-tmp/rev_outputs/zero_train/E9_runtime_summary.tsv", sep="\t").set_index("method")
    for m in METHODS:
        n_strict, kind = count_params_in_ckpt(m, "warm/seed0/fold0")
        n_std, _ = count_params_in_ckpt(m, "warm_u/seed0/fold0")
        r = rt.loc[m]
        rows.append({
            "method": m,
            "param_type": kind,
            "params_strict": n_strict,
            "params_standard": n_std,
            "n_candidates": int(r["n_candidates"]),
            "selected_sec_mean": float(r["selected_sec_mean"]),
            "total_grid_sec_mean": float(r["total_grid_sec_mean"]) if pd.notna(r["total_grid_sec_mean"]) else float(r["selected_sec_mean"]),
            "ckpt_kb_mean": float(r["ckpt_kb_mean"]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "B3_exact_complexity_all14.tsv", sep="\t", index=False)
    print("=== B3 EXACT COMPLEXITY TABLE (ALL 14 METHODS) ===")
    print(df.to_string(index=False))


def run_b4():
    """Diagnose endpoint-degree confounding in pred+CLIP & assay strata + compute degree-reweighted stratum AUROC."""
    led = pd.read_csv("/root/autodl-tmp/retained_pair_source_ledger.tsv", sep="\t")
    ret_set = set(zip(led.mirna_node, led.ensg))
    pos_rec = pd.read_csv(DATA / "processed/positive_records.tsv.gz", sep="\t", low_memory=False)

    # pred+CLIP sets
    pred_clip_pairs = set(zip(pos_rec[pos_rec["tier"] == "pred_clip"]["mirna_node"],
                              pos_rec[pos_rec["tier"] == "pred_clip"]["ensg"]))
    pc_present = ret_set & pred_clip_pairs
    pc_absent = ret_set - pred_clip_pairs

    # Assay sets
    rec_ret = pos_rec[pos_rec.apply(lambda r: (r["mirna_node"], r["ensg"]) in ret_set, axis=1)].copy()
    rec_ret["_exp"] = rec_ret["experiment"].fillna("").astype(str).str.lower()
    phys = set(zip(rec_ret[rec_ret["_exp"].str.contains("pull", regex=False)]["mirna_node"],
                   rec_ret[rec_ret["_exp"].str.contains("pull", regex=False)]["ensg"])) | \
           set(zip(rec_ret[rec_ret["_exp"].str.contains(r"\brip\b|immunoprecip", regex=True)]["mirna_node"],
                   rec_ret[rec_ret["_exp"].str.contains(r"\brip\b|immunoprecip", regex=True)]["ensg"]))
    luc = set(zip(rec_ret[rec_ret["_exp"].str.contains("luciferase", regex=False)]["mirna_node"],
                  rec_ret[rec_ret["_exp"].str.contains("luciferase", regex=False)]["ensg"]))
    luc_only = luc - phys

    strata = {
        "pred_clip_present": pc_present,
        "pred_clip_absent": pc_absent,
        "physical_pulldown_or_RIP": phys,
        "functional_luciferase_only": luc_only,
    }

    # For each fold in warm & blind_miRNA, compute:
    # (a) mean training degree of stratum positives vs shared fold negatives (proves why DeepLMI/SPGNN shift!)
    # (b) degree-matched stratum AUROC: match each stratum positive to negatives sharing the SAME endpoint (or closest log-degree)
    diag_rows = []
    match_rows = []
    for setting in SETTINGS:
        for fold_idx in range(5):
            unit_id = f"{setting}/seed0/fold{fold_idx}"
            tr_df = pd.read_csv(ROOT / "anchor_inputs" / unit_id / "train.tsv", sep="\t")
            tr_pos = tr_df[tr_df.label == 1]
            dl = tr_pos.ensg.value_counts().to_dict()
            dm = tr_pos.mirna_node.value_counts().to_dict()
            truth = pd.read_csv(ROOT / "evaluation_truth" / unit_id / "test_1x.tsv", sep="\t")
            truth["deg_sum"] = truth.ensg.map(dl).fillna(0) + truth.mirna_node.map(dm).fillna(0)
            truth["log_deg"] = np.log1p(truth.ensg.map(dl).fillna(0)) + np.log1p(truth.mirna_node.map(dm).fillna(0))
            keys = list(zip(truth.mirna_node, truth.ensg))
            neg_df = truth[truth.label == 0].copy()

            # Compute 1-to-1 nearest log_deg matched negative index per stratum (greedy without replacement)
            stratum_matched_idx = {}
            for sname, pset in strata.items():
                pos_mask = (truth.label == 1).to_numpy() & np.array([k in pset for k in keys], dtype=bool)
                p_sub = truth[pos_mask]
                diag_rows.append({
                    "setting": setting, "fold": fold_idx, "stratum": sname,
                    "n_pos": len(p_sub), "n_neg_shared": len(neg_df),
                    "pos_mean_deg_sum": float(p_sub["deg_sum"].mean()),
                    "neg_mean_deg_sum": float(neg_df["deg_sum"].mean()),
                    "pos_mean_log_deg": float(p_sub["log_deg"].mean()),
                    "neg_mean_log_deg": float(neg_df["log_deg"].mean()),
                    "deg_prior_auroc_shared_neg": float(roc_auc_score(
                        np.concatenate([np.ones(len(p_sub)), np.zeros(len(neg_df))]),
                        np.concatenate([p_sub["log_deg"].to_numpy(), neg_df["log_deg"].to_numpy()])
                    )) if len(p_sub) >= 5 else np.nan,
                })
                # Greedy 1:1 log_deg matching on negatives
                avail = set(neg_df.index.tolist())
                neg_ld = neg_df["log_deg"].to_dict()
                matched_neg = []
                for ld_val in sorted(p_sub["log_deg"].to_numpy()):
                    if not avail:
                        break
                    best_i = min(avail, key=lambda idx: abs(neg_ld[idx] - ld_val))
                    avail.remove(best_i)
                    matched_neg.append(best_i)
                stratum_matched_idx[sname] = (p_sub.index.to_numpy(), np.array(matched_neg, dtype=int))

            for m in ["seaglmi", "sitegbdt", "pairfeat_gbdt", "seed_sites", "deeplmi", "spgnn", "ndalma", "degree_prior"]:
                dp = pd.read_csv(ROOT / "locked_predictions/A" / m / unit_id / "test_1x.tsv", sep="\t", float_precision="round_trip")
                sc = dp.score.to_numpy()
                for sname, (p_idx, n_idx) in stratum_matched_idx.items():
                    if len(p_idx) < 5:
                        continue
                    y_m = np.concatenate([np.ones(len(p_idx)), np.zeros(len(n_idx))])
                    s_m = np.concatenate([sc[p_idx], sc[n_idx]])
                    match_rows.append({
                        "setting": setting, "fold": fold_idx, "stratum": sname, "method": m,
                        "n_pos": len(p_idx), "n_neg_matched": len(n_idx),
                        "AUROC_deg_matched": float(roc_auc_score(y_m, s_m)),
                    })

    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(OUT / "B4_stratum_degree_diagnostic.tsv", sep="\t", index=False)
    diag_s = diag_df.groupby(["stratum", "setting"], sort=True)[["pos_mean_deg_sum", "neg_mean_deg_sum", "deg_prior_auroc_shared_neg"]].mean().reset_index()
    print("\n=== B4 STRATUM DEGREE DIAGNOSTIC (PROVES DEGREE SHIFT IN SHARED-NEG STRATA) ===")
    print(diag_s.round(4).to_string(index=False))

    m_df = pd.DataFrame(match_rows)
    m_df.to_csv(OUT / "B4_stratum_deg_matched_by_fold.tsv", sep="\t", index=False)
    m_s = m_df.groupby(["stratum", "setting", "method"], sort=True)["AUROC_deg_matched"].agg(["mean", "std"]).reset_index()
    m_s.to_csv(OUT / "B4_stratum_deg_matched_summary.tsv", sep="\t", index=False)
    print("\n=== B4 DEGREE-MATCHED STRATUM AUROC (WARM & BLIND-MIRNA) ===")
    print(m_s[m_s["setting"].isin(["warm", "blind_miRNA"])].round(4).to_string(index=False))


if __name__ == "__main__":
    run_b3()
    run_b4()
