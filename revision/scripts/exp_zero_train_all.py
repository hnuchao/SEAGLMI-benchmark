"""Zero-training analyses on the 1,525-pair screened benchmark:
  - M4a (E1): Assay stratification (physical pull-down/RIP vs functional-only luciferase), 14 methods
  - M4b (E2): >=2 PMIDs vs 1 PMID stratification, 14 methods
  - M4c (E3): Prediction+CLIP present vs absent stratification, 14 methods
  - M5  (E4): False-negative contamination sensitivity (remove test negatives with 8mer or 7mer-m8), 14 methods
  - M7  (E5): Dev-set (1,912) <-> Screened benchmark (1,525) 4-level overlap
  - M8a (E6): Full per-fold realized 1:10 negative-to-positive ratios
  - M8b (E8): 71 warm test positives without inner-training support (with vs without, 14 methods)
  - S3b (R1 Minor 4): MMseqs2 c50 vs c80 clustering comparison on 454 retained lncRNAs
  - E9  (R1 Minor 8): Parameter counts & per-fold training times across all 14 methods
"""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, "/root/lmi_bench/baselines")
sys.path.insert(0, "/root/lmi_bench/revision/repair_screened_20261024")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

DATA = Path("/root/autodl-tmp/lmi_data")
ROOT = DATA / "results/repair_screened_20261024"
LEDGER_PATH = Path("/root/autodl-tmp/retained_pair_source_ledger.tsv")
OUT = Path("/root/autodl-tmp/rev_outputs/zero_train")
OUT.mkdir(parents=True, exist_ok=True)

SETTINGS = ["warm", "blind_lncRNA", "blind_miRNA", "blind_both"]
METHODS = [
    "seaglmi", "sitegbdt", "pairfeat_gbdt", "seed_sites",
    "deeplmi", "spgnn", "hetgat_lmi_v2", "mpgk_lmi", "tec_lncmir",
    "premli_keras224_v2", "slnpm_correct", "ndalma",
    "kmer_lr", "degree_prior",
]


def load_locked_pred_and_truth(method, unit_id, split="test_1x"):
    p = ROOT / "locked_predictions/A" / method / unit_id / f"{split}.tsv"
    t = ROOT / "evaluation_truth" / unit_id / f"{split}.tsv"
    dp = pd.read_csv(p, sep="\t", float_precision="round_trip")
    dt = pd.read_csv(t, sep="\t")
    assert dp[["mirna_node", "ensg"]].equals(dt[["mirna_node", "ensg"]])
    dp["label"] = dt["label"].to_numpy()
    return dp


def eval_positive_strata(strata_dict, tag):
    """Filter positives to each stratum set; keep ALL original fold negatives."""
    rows = []
    for setting in SETTINGS:
        for fold_idx in range(5):
            unit_id = f"{setting}/seed0/fold{fold_idx}"
            for method in METHODS:
                df = load_locked_pred_and_truth(method, unit_id, "test_1x")
                keys = list(zip(df.mirna_node, df.ensg))
                y = df.label.to_numpy()
                s = df.score.to_numpy()
                neg_mask = (y == 0)
                for sname, pset in strata_dict.items():
                    pos_mask = (y == 1) & np.array([k in pset for k in keys], dtype=bool)
                    n_pos = int(pos_mask.sum())
                    n_neg = int(neg_mask.sum())
                    if n_pos >= 5:
                        keep = pos_mask | neg_mask
                        auroc = float(roc_auc_score(y[keep], s[keep]))
                        ap = float(average_precision_score(y[keep], s[keep]))
                    else:
                        auroc, ap = np.nan, np.nan
                    rows.append({
                        "axis": tag, "stratum": sname, "method": method,
                        "setting": setting, "fold": fold_idx,
                        "n_pos": n_pos, "n_neg": n_neg, "AUROC": auroc, "AP": ap,
                    })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT / f"{tag}_by_fold.tsv", sep="\t", index=False)
    summ = (
        df_out.groupby(["axis", "stratum", "method", "setting"], sort=True)
        .agg(
            n_folds_valid=("AUROC", lambda x: int(x.notna().sum())),
            pos_min=("n_pos", "min"),
            pos_max=("n_pos", "max"),
            neg_min=("n_neg", "min"),
            neg_max=("n_neg", "max"),
            AUROC_mean=("AUROC", "mean"),
            AUROC_std=("AUROC", "std"),
            AP_mean=("AP", "mean"),
            AP_std=("AP", "std"),
        )
        .reset_index()
    )
    summ.to_csv(OUT / f"{tag}_summary.tsv", sep="\t", index=False)
    return df_out, summ


def main():
    t0 = time.monotonic()
    ledger = pd.read_csv(LEDGER_PATH, sep="\t")
    assert len(ledger) == 1525, f"Expected 1525 retained pairs, got {len(ledger)}"
    retained_set = set(zip(ledger.mirna_node, ledger.ensg))

    pairs_all = pd.read_csv(DATA / "processed/pairs_all.tsv", sep="\t")
    pos_rec = pd.read_csv(DATA / "processed/positive_records.tsv.gz", sep="\t", low_memory=False)
    print(f"Loaded ledger={len(ledger)}, pairs_all={len(pairs_all)}, pos_rec={len(pos_rec)}", flush=True)
    print("pairs_all cols:", list(pairs_all.columns))
    print("pos_rec cols:", list(pos_rec.columns))

    # --- M4a (E1): Assay stratification (physical binding vs functional-only) ---
    rec_ret = pos_rec[pos_rec.apply(lambda r: (r["mirna_node"], r["ensg"]) in retained_set, axis=1)].copy()
    exp_col = "experiment" if "experiment" in rec_ret.columns else [c for c in rec_ret.columns if "exp" in c.lower()][0]
    rec_ret["_exp"] = rec_ret[exp_col].fillna("").astype(str).str.lower()

    # Use exact assay regex matching s04_pairs.py logic
    has_pulldown = set(zip(rec_ret[rec_ret["_exp"].str.contains("pull", regex=False)]["mirna_node"],
                           rec_ret[rec_ret["_exp"].str.contains("pull", regex=False)]["ensg"]))
    has_rip = set(zip(rec_ret[rec_ret["_exp"].str.contains(r"\brip\b|immunoprecip", regex=True)]["mirna_node"],
                      rec_ret[rec_ret["_exp"].str.contains(r"\brip\b|immunoprecip", regex=True)]["ensg"]))
    has_luc = set(zip(rec_ret[rec_ret["_exp"].str.contains("luciferase", regex=False)]["mirna_node"],
                      rec_ret[rec_ret["_exp"].str.contains("luciferase", regex=False)]["ensg"]))
    physical_set = has_pulldown | has_rip
    luc_plus_phys = has_luc & physical_set
    luc_only_set = has_luc - physical_set
    other_lt_set = retained_set - physical_set - has_luc
    print(f"[M4a] Retained=1525 | physical(pull-down|RIP)={len(physical_set)} (pull-down={len(has_pulldown)}, RIP={len(has_rip)}) | "
          f"luc+phys={len(luc_plus_phys)} | luc_only(functional)={len(luc_only_set)} | other={len(other_lt_set)}", flush=True)
    eval_positive_strata({
        "physical_pulldown_or_RIP": physical_set,
        "luciferase_plus_pulldown_or_RIP": luc_plus_phys,
        "functional_luciferase_only": luc_only_set,
    }, "M4a_assay_strata")

    # --- M4b (E2): >=2 PMIDs vs 1 PMID ---
    pmid_counts = ledger["listed_pmids"].fillna("").astype(str).apply(lambda s: len([x for x in s.split(";") if x.strip()]))
    ge2_pmid = set(zip(ledger[pmid_counts >= 2]["mirna_node"], ledger[pmid_counts >= 2]["ensg"]))
    eq1_pmid = set(zip(ledger[pmid_counts == 1]["mirna_node"], ledger[pmid_counts == 1]["ensg"]))
    assert len(ge2_pmid) + len(eq1_pmid) == 1525
    print(f"[M4b] >=2 PMIDs: {len(ge2_pmid)}, 1 PMID: {len(eq1_pmid)} (sum={len(ge2_pmid)+len(eq1_pmid)})", flush=True)
    eval_positive_strata({
        "ge2_PMIDs": ge2_pmid,
        "single_PMID": eq1_pmid,
    }, "M4b_pmid_strata")

    # --- M4c (E3): Prediction+CLIP present vs absent ---
    # Check tier column in pos_rec or pairs_all
    tier_col = "tier" if "tier" in pos_rec.columns else ("evidence_tier" if "evidence_tier" in pos_rec.columns else None)
    if tier_col:
        pred_clip_pairs = set(zip(pos_rec[pos_rec[tier_col] == "pred_clip"]["mirna_node"],
                                  pos_rec[pos_rec[tier_col] == "pred_clip"]["ensg"]))
    else:
        # fallback: check encori column in pairs_all
        enc_cols = [c for c in pairs_all.columns if "encori" in c.lower() or "pred_clip" in c.lower()]
        print("Using pairs_all cols for pred_clip:", enc_cols)
        mask = pairs_all[enc_cols].fillna(0).astype(bool).any(axis=1)
        pred_clip_pairs = set(zip(pairs_all[mask]["mirna_node"], pairs_all[mask]["ensg"]))
    pc_present = retained_set & pred_clip_pairs
    pc_absent = retained_set - pred_clip_pairs
    print(f"[M4c] pred+CLIP present={len(pc_present)}, absent={len(pc_absent)} (sum={len(pc_present)+len(pc_absent)})", flush=True)
    eval_positive_strata({
        "pred_clip_present": pc_present,
        "pred_clip_absent": pc_absent,
    }, "M4c_predclip_strata")

    # --- M5 (E4): False-negative contamination sensitivity ---
    sites = pd.read_parquet(DATA / "results/features/sites.parquet", columns=["mirna_node", "ensg", "type"])
    strong_site_pairs = set(zip(sites[sites["type"].isin(["8mer", "7mer-m8"])]["mirna_node"],
                                sites[sites["type"].isin(["8mer", "7mer-m8"])]["ensg"]))
    any_canon_pairs = set(zip(sites[sites["type"].isin(["8mer", "7mer-m8", "7mer-A1"])]["mirna_node"],
                              sites[sites["type"].isin(["8mer", "7mer-m8", "7mer-A1"])]["ensg"]))
    fn_rows = []
    for setting in SETTINGS:
        for fold_idx in range(5):
            unit_id = f"{setting}/seed0/fold{fold_idx}"
            for method in METHODS:
                df = load_locked_pred_and_truth(method, unit_id, "test_1x")
                keys = list(zip(df.mirna_node, df.ensg))
                y = df.label.to_numpy()
                s = df.score.to_numpy()
                has_strong = np.array([k in strong_site_pairs for k in keys], dtype=bool)
                has_7mer = np.array([k in any_canon_pairs for k in keys], dtype=bool)
                for filter_name, drop_neg_mask in [
                    ("all_negatives", np.zeros(len(df), dtype=bool)),
                    ("drop_neg_8mer_7m8", (y == 0) & has_strong),
                    ("drop_neg_8mer_7m8_7A1", (y == 0) & has_7mer),
                ]:
                    keep = ~drop_neg_mask
                    n_neg_tot = int((y == 0).sum())
                    n_neg_drop = int(drop_neg_mask.sum())
                    fn_rows.append({
                        "filter": filter_name, "method": method, "setting": setting, "fold": fold_idx,
                        "n_pos": int((y == 1).sum()),
                        "n_neg_total": n_neg_tot,
                        "n_neg_dropped": n_neg_drop,
                        "n_neg_kept": n_neg_tot - n_neg_drop,
                        "pct_neg_dropped": 100.0 * n_neg_drop / n_neg_tot,
                        "AUROC": float(roc_auc_score(y[keep], s[keep])),
                        "AP": float(average_precision_score(y[keep], s[keep])),
                    })
    fn_df = pd.DataFrame(fn_rows)
    fn_df.to_csv(OUT / "M5_false_negative_by_fold.tsv", sep="\t", index=False)
    fn_summ = fn_df.groupby(["filter", "method", "setting"], sort=True).agg(
        pct_neg_dropped_mean=("pct_neg_dropped", "mean"),
        n_neg_kept_mean=("n_neg_kept", "mean"),
        AUROC_mean=("AUROC", "mean"),
        AUROC_std=("AUROC", "std"),
        AP_mean=("AP", "mean"),
        AP_std=("AP", "std"),
    ).reset_index()
    fn_summ.to_csv(OUT / "M5_false_negative_summary.tsv", sep="\t", index=False)
    print("[M5] False-negative sensitivity done.", flush=True)

    # --- M7 (E5): Dev-set (1,912) <-> Screened (1,525) 4-level overlap ---
    lt_dev = pairs_all[pairs_all["best_tier"] == "low_throughput"].copy()
    assert len(lt_dev) == 1912, f"Expected 1912 dev LT pairs, got {len(lt_dev)}"
    mi_nodes = pd.read_csv(DATA / "processed/benchmark_lt/nodes_miRNA.tsv", sep="\t")
    mi_seed = dict(zip(mi_nodes["mirna_node"], mi_nodes["seq"].str.upper().str.replace("T", "U").str[1:8]))

    dev_pairs = set(zip(lt_dev["mirna_node"], lt_dev["ensg"]))
    dev_lncs = set(lt_dev["ensg"])
    dev_mirnas = set(lt_dev["mirna_node"])
    dev_seeds = {mi_seed[m] for m in dev_mirnas if m in mi_seed}

    scr_pairs = retained_set
    scr_lncs = set(ledger["ensg"])
    scr_mirnas = set(ledger["mirna_node"])
    scr_seeds = {mi_seed[m] for m in scr_mirnas if m in mi_seed}

    # Citation components for dev 1,912 vs screened 1,525 using same PMID graph logic
    import re
    from collections import defaultdict
    rec_ok = pos_rec[pos_rec["status"] == "ok"] if "status" in pos_rec.columns else pos_rec
    pmid_col = "pmid" if "pmid" in rec_ok.columns else [c for c in rec_ok.columns if "pmid" in c.lower()][0]
    pair_to_pmids = defaultdict(set)
    for m, l, pv in zip(rec_ok["mirna_node"], rec_ok["ensg"], rec_ok[pmid_col].fillna("").astype(str)):
        for tok in re.findall(r"\b\d{5,9}\b", pv):
            pair_to_pmids[(m, l)].add(tok)
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for k, pmids in pair_to_pmids.items():
        plist = list(pmids)
        for p in plist:
            find(p)
        for p in plist[1:]:
            union(plist[0], p)
    dev_comps = {find(next(iter(pair_to_pmids[k]))) for k in dev_pairs if pair_to_pmids[k]}
    scr_comps = {find(next(iter(pair_to_pmids[k]))) for k in scr_pairs if pair_to_pmids[k]}
    dev_no_pmid = sum(1 for k in dev_pairs if not pair_to_pmids[k])

    overlap_rows = [
        {"level": "Pair", "dev_1912_count": len(dev_pairs), "screened_1525_count": len(scr_pairs),
         "overlap_count": len(dev_pairs & scr_pairs), "pct_of_dev": 100.0 * len(dev_pairs & scr_pairs) / len(dev_pairs),
         "pct_of_screened": 100.0 * len(dev_pairs & scr_pairs) / len(scr_pairs)},
        {"level": "lncRNA_gene", "dev_1912_count": len(dev_lncs), "screened_1525_count": len(scr_lncs),
         "overlap_count": len(dev_lncs & scr_lncs), "pct_of_dev": 100.0 * len(dev_lncs & scr_lncs) / len(dev_lncs),
         "pct_of_screened": 100.0 * len(dev_lncs & scr_lncs) / len(scr_lncs)},
        {"level": "miRNA_mature", "dev_1912_count": len(dev_mirnas), "screened_1525_count": len(scr_mirnas),
         "overlap_count": len(dev_mirnas & scr_mirnas), "pct_of_dev": 100.0 * len(dev_mirnas & scr_mirnas) / len(dev_mirnas),
         "pct_of_screened": 100.0 * len(dev_mirnas & scr_mirnas) / len(scr_mirnas)},
        {"level": "miRNA_seed_family", "dev_1912_count": len(dev_seeds), "screened_1525_count": len(scr_seeds),
         "overlap_count": len(dev_seeds & scr_seeds), "pct_of_dev": 100.0 * len(dev_seeds & scr_seeds) / len(dev_seeds),
         "pct_of_screened": 100.0 * len(dev_seeds & scr_seeds) / len(scr_seeds)},
        {"level": "citation_component_with_pmid", "dev_1912_count": len(dev_comps), "screened_1525_count": len(scr_comps),
         "overlap_count": len(dev_comps & scr_comps), "pct_of_dev": 100.0 * len(dev_comps & scr_comps) / len(dev_comps),
         "pct_of_screened": 100.0 * len(dev_comps & scr_comps) / len(scr_comps)},
    ]
    ov_df = pd.DataFrame(overlap_rows)
    ov_df.to_csv(OUT / "M7_dev_benchmark_overlap.tsv", sep="\t", index=False)
    print(f"[M7] Overlap table (dev pairs without PMID={dev_no_pmid}):\n{ov_df.to_string(index=False)}", flush=True)

    # --- M8a (E6): Realized 1:10 negative-to-positive ratios per fold ---
    am = pd.read_csv(ROOT / "evaluation/A/metrics_by_fold.tsv", sep="\t")
    r10 = am[(am["method"] == "seaglmi") & (am["ratio"] == 10)][
        ["protocol", "setting", "fold", "positive", "negative", "actual_negative_ratio"]
    ].sort_values(["protocol", "setting", "fold"])
    r10["realized_prevalence"] = r10["positive"] / (r10["positive"] + r10["negative"])
    r10.to_csv(OUT / "M8a_realized_ratio10_by_fold.tsv", sep="\t", index=False)
    r10_summ = r10.groupby(["protocol", "setting"], sort=True).agg(
        ratio_mean=("actual_negative_ratio", "mean"),
        ratio_min=("actual_negative_ratio", "min"),
        ratio_max=("actual_negative_ratio", "max"),
        prev_mean=("realized_prevalence", "mean"),
    ).reset_index()
    r10_summ.to_csv(OUT / "M8a_realized_ratio10_summary.tsv", sep="\t", index=False)
    print(f"[M8a] Realized 1:10 ratios:\n{r10_summ.to_string(index=False)}", flush=True)

    # --- M8b (E8): 71 warm test positives lacking inner-training support ---
    warm_71_counts = []
    warm_rows = []
    for proto, suf in [("strict", ""), ("standard", "_u")]:
        for fold_idx in range(5):
            unit_id = f"warm{suf}/seed0/fold{fold_idx}"
            tr_df = pd.read_csv(ROOT / "anchor_inputs" / unit_id / "train.tsv", sep="\t")
            tr_pos = tr_df[tr_df["label"] == 1]
            tr_lncs = set(tr_pos["ensg"])
            tr_mirnas = set(tr_pos["mirna_node"])

            truth = pd.read_csv(ROOT / "evaluation_truth" / unit_id / "test_1x.tsv", sep="\t")
            pos_mask = truth["label"] == 1
            lacks_lnc = pos_mask & (~truth["ensg"].isin(tr_lncs))
            lacks_mi = pos_mask & (~truth["mirna_node"].isin(tr_mirnas))
            lacks_any = lacks_lnc | lacks_mi
            if proto == "strict":
                warm_71_counts.append((fold_idx, int(pos_mask.sum()), int(lacks_any.sum()), int(lacks_lnc.sum()), int(lacks_mi.sum())))

            for method in METHODS:
                df = load_locked_pred_and_truth(method, unit_id, "test_1x")
                y = df.label.to_numpy()
                s = df.score.to_numpy()
                keep = ~lacks_any.to_numpy()
                # Also inspect score stats on the 71 unsupported vs supported positives
                s_unsup = s[lacks_any.to_numpy()]
                s_sup = s[(y == 1) & keep]
                warm_rows.append({
                    "protocol": proto, "method": method, "fold": fold_idx,
                    "n_pos_all": int((y == 1).sum()),
                    "n_pos_unsupported": int(lacks_any.sum()),
                    "AUROC_all": float(roc_auc_score(y, s)),
                    "AUROC_excl71": float(roc_auc_score(y[keep], s[keep])),
                    "AP_all": float(average_precision_score(y, s)),
                    "AP_excl71": float(average_precision_score(y[keep], s[keep])),
                    "delta_AUROC": float(roc_auc_score(y[keep], s[keep]) - roc_auc_score(y, s)),
                    "mean_score_unsup": float(np.mean(s_unsup)) if len(s_unsup) else np.nan,
                    "mean_score_sup": float(np.mean(s_sup)) if len(s_sup) else np.nan,
                })
    print("[M8b] Warm unsupported counts per fold (fold, pos, lacks_any, lacks_lnc, lacks_mi):", warm_71_counts,
          "TOTAL=", sum(x[2] for x in warm_71_counts), flush=True)
    w71_df = pd.DataFrame(warm_rows)
    w71_df.to_csv(OUT / "M8b_warm71_by_fold.tsv", sep="\t", index=False)
    w71_summ = w71_df.groupby(["protocol", "method"], sort=True).agg(
        AUROC_all_mean=("AUROC_all", "mean"),
        AUROC_all_std=("AUROC_all", "std"),
        AUROC_excl71_mean=("AUROC_excl71", "mean"),
        AUROC_excl71_std=("AUROC_excl71", "std"),
        delta_AUROC_mean=("delta_AUROC", "mean"),
        AP_all_mean=("AP_all", "mean"),
        AP_excl71_mean=("AP_excl71", "mean"),
    ).reset_index()
    w71_summ.to_csv(OUT / "M8b_warm71_summary.tsv", sep="\t", index=False)

    # --- S3b (R1 Minor 4): MMseqs2 c50 vs c80 clustering on the 454 retained lncRNAs ---
    c50 = pd.read_csv(DATA / "processed/mmseqs/c50_cluster.tsv", sep="\t", header=None, names=["rep", "member"])
    c80 = pd.read_csv(DATA / "processed/mmseqs/c80_cluster.tsv", sep="\t", header=None, names=["rep", "member"])
    c50_ret = c50[c50["member"].isin(scr_lncs)]
    c80_ret = c80[c80["member"].isin(scr_lncs)]
    c50_map = dict(zip(c50_ret["member"], c50_ret["rep"]))
    c80_map = dict(zip(c80_ret["member"], c80_ret["rep"]))
    # Check cluster sizes & fold separation
    def cluster_stats(df_c, label):
        sz = df_c.groupby("rep")["member"].size()
        return {
            "threshold": label,
            "n_retained_lncRNAs": len(df_c),
            "n_clusters": int(len(sz)),
            "n_multi_member_clusters": int((sz > 1).sum()),
            "n_lncRNAs_in_multi_clusters": int(sz[sz > 1].sum()),
            "largest_cluster": int(sz.max()),
        }
    # How many c50 homologous pairs (same c50 cluster, different genes) are split into different c80 clusters?
    c50_groups = c50_ret.groupby("rep")["member"].apply(list)
    hom_pairs_c50 = 0
    hom_pairs_split_in_c80 = 0
    for members in c50_groups:
        if len(members) > 1:
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    hom_pairs_c50 += 1
                    if c80_map.get(members[i]) != c80_map.get(members[j]):
                        hom_pairs_split_in_c80 += 1
    # Check blind_lncRNA fold integrity: 0 same-c50-cluster genes across folds
    lnc_fold = ledger.drop_duplicates("ensg").set_index("ensg")["A_blind_lncRNA_outer_test_fold"].to_dict()
    c50_cross_fold = sum(
        1 for members in c50_groups if len({lnc_fold[g] for g in members if g in lnc_fold}) > 1
    )
    mm_df = pd.DataFrame([
        {**cluster_stats(c50_ret, "50%_id_80%_cov"), "c50_gene_pairs": hom_pairs_c50, "c50_pairs_unclustered_at_80": hom_pairs_split_in_c80, "c50_cross_fold_leaks": c50_cross_fold},
        {**cluster_stats(c80_ret, "80%_id_80%_cov"), "c50_gene_pairs": hom_pairs_c50, "c50_pairs_unclustered_at_80": hom_pairs_split_in_c80, "c50_cross_fold_leaks": c50_cross_fold},
    ])
    mm_df.to_csv(OUT / "S3b_mmseqs_c50_vs_c80.tsv", sep="\t", index=False)
    print(f"[S3b] MMseqs2 clustering:\n{mm_df.to_string(index=False)}", flush=True)

    # --- E9 (R1 Minor 8): Runtime & checkpoint size stats from A_training selected.json ---
    rt_rows = []
    for method in METHODS:
        for setting in SETTINGS:
            for proto, suf in [("strict", ""), ("standard", "_u")]:
                for fold_idx in range(5):
                    unit_id = f"{setting}{suf}/seed0/fold{fold_idx}"
                    base = ROOT / "A_training" / method / unit_id
                    sel = json.loads((base / "selected.json").read_text())
                    secs = sel.get("seconds", np.nan)
                    # Sum candidate training time if grid search exists
                    cand_dir = base / "candidates"
                    total_grid_secs = np.nan
                    n_cands = 1
                    if cand_dir.exists():
                        c_jsons = list(cand_dir.glob("*/candidate.json"))
                        n_cands = len(c_jsons)
                        c_secs = [json.loads(p.read_text()).get("seconds", np.nan) for p in c_jsons]
                        if any(np.isfinite(c_secs)):
                            total_grid_secs = float(np.nansum(c_secs))
                            if not np.isfinite(secs):
                                secs = float(np.nanmean(c_secs))
                    cbase = (base / "candidates" / sel["candidate_id"]) if "candidate_id" in sel else base
                    ckpts = [p for p in cbase.glob("checkpoint.*") if p.suffix in [".pt", ".pkl", ".npz"]]
                    ckpt_kb = ckpts[0].stat().st_size / 1024.0 if ckpts else 0.0
                    rt_rows.append({
                        "method": method, "protocol": proto, "setting": setting, "fold": fold_idx,
                        "n_candidates": n_cands, "selected_seconds": secs, "total_grid_seconds": total_grid_secs,
                        "checkpoint_kb": ckpt_kb,
                    })
    rt_df = pd.DataFrame(rt_rows)
    rt_df.to_csv(OUT / "E9_runtime_by_fold.tsv", sep="\t", index=False)
    rt_summ = rt_df.groupby("method", sort=True).agg(
        n_candidates=("n_candidates", "max"),
        selected_sec_mean=("selected_seconds", "mean"),
        selected_sec_std=("selected_seconds", "std"),
        total_grid_sec_mean=("total_grid_seconds", "mean"),
        ckpt_kb_mean=("checkpoint_kb", "mean"),
    ).reset_index()
    rt_summ.to_csv(OUT / "E9_runtime_summary.tsv", sep="\t", index=False)
    print(f"[E9] Runtime summary:\n{rt_summ.to_string(index=False)}", flush=True)
    print(f"[ZERO_TRAIN] ALL COMPLETE in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
