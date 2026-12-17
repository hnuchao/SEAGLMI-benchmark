"""M6: Screened-benchmark interpretability (Fig 4a attention site-type distribution + Fig 4c SiteGBDT permutation importance).
Runs on the 1,525-pair screened benchmark using the locked A_training checkpoints (zero retraining).
"""
import json, os, pickle, sys, time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, "/root/lmi_bench/baselines")
sys.path.insert(0, "/root/lmi_bench/revision/repair_screened_20261024")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

_orig_torch_load = torch.load
def _compat_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _compat_torch_load

import train_runtime as tr
import seaglmi2_run as sm
import simple_baselines as sb
from site_train_preprocessing import TrainingSiteInputs
from site_utils import AGG_COLS, TYPES, pair_matrix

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


def run_fig4a_attention(pre, out_dir):
    print("[M6] Running Fig 4a: SEAGLMI attention site-type analysis on screened benchmark...", flush=True)
    dev = pre.data.device
    records = []
    for setting in SETTINGS:
        for fold_idx in range(5):
            unit_id = f"{setting}/seed0/fold{fold_idx}"
            fold = SimpleFold(unit_id)
            d = pre.fit_anchor(fold)
            ckpt_path = tr.ROOT / "A_training/seaglmi" / unit_id / "checkpoint.pt"
            z = torch.load(ckpt_path, map_location=dev)
            a = z["args"]
            model = sm.SEAGLMI2(
                len(d.agg_mu),
                pairmap=not a["no_pairmap"], biophys=not a["no_biophys"],
                use_global=not a["no_global"], attn=not a["no_attn"],
                deg_prior=a["deg_prior"], nbr=a["nbr"], expr=a["expr"], coop=a["coop"],
            ).to(dev)
            model.load_state_dict(z["state"])
            model.eval()

            truth = pd.read_csv(tr.ROOT / "evaluation_truth" / unit_id / "test_1x.tsv", sep="\t")
            scores, best_sites = sm.predict(model, d, truth[["mirna_node", "ensg"]], with_sites=True)
            best_map = {(m, l): (r, t, w, ns) for (m, l, r, t, w, ns) in best_sites}

            for row, sc in zip(truth.itertuples(index=False), scores):
                key = (row.mirna_node, row.ensg)
                has_sites = key in d.sites
                if has_sites:
                    _, _, ranks = d.sites[key]
                    strongest_rank = int(ranks.min())
                    strongest_type = TYPES[strongest_rank]
                    n_distinct_types = int(len(set(ranks.tolist())))
                    top_idx, top_type, top_w, n_bag = best_map[key]
                    top_rank = TYPES.index(top_type)
                else:
                    strongest_rank = len(TYPES)
                    strongest_type = "none"
                    n_distinct_types = 0
                    top_idx, top_type, top_w, n_bag = -1, "none", 0.0, 0
                    top_rank = len(TYPES)
                records.append({
                    "setting": setting,
                    "fold": fold_idx,
                    "mirna_node": row.mirna_node,
                    "ensg": row.ensg,
                    "label": int(row.label),
                    "score": float(sc),
                    "has_sites": has_sites,
                    "n_bag_sites": n_bag,
                    "n_distinct_types": n_distinct_types,
                    "strongest_type": strongest_type,
                    "top_attn_type": top_type,
                    "top_attn_weight": float(top_w),
                    "strongest_is_strong": strongest_type in ("8mer", "7mer-m8"),
                    "top_is_strong": top_type in ("8mer", "7mer-m8"),
                    "top_eq_strongest": (top_type == strongest_type) if has_sites else False,
                    "weaker_chosen": (top_rank > strongest_rank) if has_sites else False,
                })

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "M6_fig4a_attention_instances.tsv", sep="\t", index=False)

    # Summarize both: (1) unique (mirna_node, ensg, label) preferring warm first, (2) all instances, (3) per-setting
    setting_order = {s: i for i, s in enumerate(SETTINGS)}
    df_ord = df.assign(_sord=df["setting"].map(setting_order)).sort_values(["_sord", "fold"])
    dedup = df_ord.drop_duplicates(subset=["mirna_node", "ensg", "label"], keep="first")

    def summarize_group(sub, scope_name):
        out = []
        for lbl, lbl_name in [(1, "positive"), (0, "negative")]:
            g = sub[sub["label"] == lbl]
            g_sites = g[g["has_sites"]]
            g_ge2 = g_sites[g_sites["n_distinct_types"] >= 2]
            out.append({
                "scope": scope_name,
                "label": lbl_name,
                "n_all_pairs": len(g),
                "n_with_sites": len(g_sites),
                "n_ge2_types": len(g_ge2),
                "pct_strongest_8mer_7m8_all": 100.0 * g["strongest_is_strong"].mean(),
                "pct_top_attn_8mer_7m8_all": 100.0 * g["top_is_strong"].mean(),
                "pct_strongest_8mer_7m8_with_sites": 100.0 * g_sites["strongest_is_strong"].mean() if len(g_sites) else np.nan,
                "pct_top_attn_8mer_7m8_with_sites": 100.0 * g_sites["top_is_strong"].mean() if len(g_sites) else np.nan,
                "pct_top_eq_strongest_with_sites": 100.0 * g_sites["top_eq_strongest"].mean() if len(g_sites) else np.nan,
                "pct_weaker_chosen_ge2_types": 100.0 * g_ge2["weaker_chosen"].mean() if len(g_ge2) else np.nan,
            })
        return out

    summ_rows = []
    summ_rows.extend(summarize_group(dedup, "unique_pair_label"))
    summ_rows.extend(summarize_group(df, "all_instances"))
    for s in SETTINGS:
        summ_rows.extend(summarize_group(df[df["setting"] == s], f"setting_{s}"))
    summ_df = pd.DataFrame(summ_rows)
    summ_df.to_csv(out_dir / "M6_fig4a_attention_summary.tsv", sep="\t", index=False)

    # Also full breakdown by exact site type (8mer, 7mer-m8, 7mer-A1, 6mer, offset6, none)
    type_rows = []
    for lbl, lbl_name in [(1, "positive"), (0, "negative")]:
        g = dedup[dedup["label"] == lbl]
        for t in TYPES + ["none"]:
            type_rows.append({
                "label": lbl_name,
                "site_type": t,
                "strongest_count": int((g["strongest_type"] == t).sum()),
                "strongest_pct": 100.0 * (g["strongest_type"] == t).mean(),
                "top_attn_count": int((g["top_attn_type"] == t).sum()),
                "top_attn_pct": 100.0 * (g["top_attn_type"] == t).mean(),
            })
    pd.DataFrame(type_rows).to_csv(out_dir / "M6_fig4a_sitetype_breakdown.tsv", sep="\t", index=False)
    print(summ_df.to_string(index=False), flush=True)


def run_fig4c_gbdt_importance(pre, out_dir, n_repeats=20):
    print("[M6] Running Fig 4c: SiteGBDT permutation importance on screened benchmark...", flush=True)
    def gc(s): return (s.upper().count("G") + s.upper().count("C")) / max(len(s), 1)
    base_names = list(AGG_COLS) + ["miRNA_GC", "seed_GC", "miRNA_len", "lncRNA_GC"]
    ctx_names = [
        "deg_lnc", "deg_mi",
        "nbr_lnc_has_partners", "nbr_lnc_same_seed_any", "nbr_lnc_same_seed_logcnt", "nbr_lnc_max_seed_id",
        "nbr_mi_has_partners", "nbr_mi_max_kmer_sim", "nbr_mi_mean_kmer_sim",
        "expr_lnc_mean", "expr_lnc_frac", "expr_mi_mean", "expr_lnc_miss", "expr_mi_miss",
    ]

    rng = np.random.default_rng(42)
    rows = []
    for protocol in ["strict", "standard"]:
        feat_names = base_names + (ctx_names if protocol == "standard" else [])
        for setting in SETTINGS:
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
                    if eval_split == "val":
                        edf = fold.data["val"]
                    else:
                        edf = pd.read_csv(tr.ROOT / "evaluation_truth" / unit_id / "test_1x.tsv", sep="\t")
                    X = build_X(edf)
                    y = edf.label.to_numpy()
                    base_auc = float(roc_auc_score(y, model.predict_proba(X)[:, 1]))
                    for j, fname in enumerate(feat_names):
                        drops = []
                        orig_col = X[:, j].copy()
                        for _ in range(n_repeats):
                            X[:, j] = rng.permutation(orig_col)
                            auc_p = float(roc_auc_score(y, model.predict_proba(X)[:, 1]))
                            drops.append(base_auc - auc_p)
                        X[:, j] = orig_col
                        rows.append({
                            "protocol": protocol,
                            "eval_split": eval_split,
                            "setting": setting,
                            "fold": fold_idx,
                            "feature": fname,
                            "base_auc": base_auc,
                            "auroc_drop_mean": float(np.mean(drops)),
                            "auroc_drop_std": float(np.std(drops, ddof=1)),
                        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "M6_fig4c_gbdt_perm_by_fold.tsv", sep="\t", index=False)

    summ_all = (
        df.groupby(["protocol", "eval_split", "feature"], sort=False)["auroc_drop_mean"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values(["protocol", "eval_split", "mean"], ascending=[True, True, False])
    )
    summ_all.to_csv(out_dir / "M6_fig4c_gbdt_perm_summary.tsv", sep="\t", index=False)

    summ_set = (
        df.groupby(["protocol", "eval_split", "setting", "feature"], sort=False)["auroc_drop_mean"]
        .agg(["mean", "std"])
        .reset_index()
    )
    summ_set.to_csv(out_dir / "M6_fig4c_gbdt_perm_by_setting.tsv", sep="\t", index=False)
    print("Top 10 features (strict, val):")
    print(summ_all[(summ_all["protocol"] == "strict") & (summ_all["eval_split"] == "val")].head(10).to_string(index=False))
    print("Top 10 features (standard, val):")
    print(summ_all[(summ_all["protocol"] == "standard") & (summ_all["eval_split"] == "val")].head(10).to_string(index=False))


def main():
    out_dir = Path("/root/autodl-tmp/rev_outputs/M6_interp")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    pre = TrainingSiteInputs(torch.device("cuda:0"))
    run_fig4a_attention(pre, out_dir)
    run_fig4c_gbdt_importance(pre, out_dir, n_repeats=20)
    print(f"[M6] ALL DONE in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
