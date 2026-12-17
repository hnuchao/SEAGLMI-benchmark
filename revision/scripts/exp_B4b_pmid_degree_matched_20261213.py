"""B4b: within-stratum 1:1 endpoint log-degree matching for the replication (PMID-count) strata.

Re-uses the exact matching logic of exp_B3_B4_params_degree_strata.py::run_b4 (greedy nearest log-degree
negative without replacement, positives processed in ascending log-degree), applied to the two PMID strata
(>=2 listed PMIDs vs 1 PMID; definition identical to exp_zero_train_all.py M4b).  Inputs are the locked
predictions of the screened A-phase (read-only).  Nothing is trained.

Usage:  python exp_B4b_pmid_degree_matched_20261213.py <results_root> <ledger_tsv> <out_dir>
  results_root : folder that contains anchor_inputs/, evaluation_truth/, locked_predictions/A/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    n1 = int(y.sum()); n0 = len(y) - n1
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


ROOT = Path(sys.argv[1]); LEDGER = Path(sys.argv[2]); OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
SETTINGS = ["warm", "blind_lncRNA", "blind_miRNA", "blind_both"]
METHODS = ["seaglmi", "sitegbdt", "pairfeat_gbdt", "seed_sites", "deeplmi", "spgnn", "ndalma", "degree_prior"]

led = pd.read_csv(LEDGER, sep="\t")
assert len(led) == 1525
npm = led["listed_pmids"].fillna("").astype(str).apply(lambda s: len([x for x in s.split(";") if x.strip()]))
ge2 = set(zip(led[npm >= 2].mirna_node, led[npm >= 2].ensg))
eq1 = set(zip(led[npm == 1].mirna_node, led[npm == 1].ensg))
assert len(ge2) + len(eq1) == 1525, (len(ge2), len(eq1))
strata = {"ge2_PMIDs": ge2, "single_PMID": eq1}
print("strata sizes:", {k: len(v) for k, v in strata.items()}, flush=True)

diag, matched, shared = [], [], []
for setting in SETTINGS:
    for fold in range(5):
        unit = f"{setting}/seed0/fold{fold}"
        tr = pd.read_csv(ROOT / "anchor_inputs" / unit / "train.tsv", sep="\t")
        trp = tr[tr.label == 1]
        dl = trp.ensg.value_counts().to_dict(); dm = trp.mirna_node.value_counts().to_dict()
        truth = pd.read_csv(ROOT / "evaluation_truth" / unit / "test_1x.tsv", sep="\t").reset_index(drop=True)
        truth["deg_sum"] = truth.ensg.map(dl).fillna(0) + truth.mirna_node.map(dm).fillna(0)
        truth["log_deg"] = np.log1p(truth.ensg.map(dl).fillna(0)) + np.log1p(truth.mirna_node.map(dm).fillna(0))
        keys = list(zip(truth.mirna_node, truth.ensg))
        neg = truth[truth.label == 0]
        idx_sets = {}
        for sname, pset in strata.items():
            pos_mask = (truth.label == 1).to_numpy() & np.array([k in pset for k in keys], dtype=bool)
            p_sub = truth[pos_mask]
            diag.append({"setting": setting, "fold": fold, "stratum": sname, "n_pos": len(p_sub), "n_neg_shared": len(neg),
                         "pos_mean_log_deg": float(p_sub.log_deg.mean()) if len(p_sub) else np.nan,
                         "neg_mean_log_deg": float(neg.log_deg.mean())})
            avail = set(neg.index.tolist()); nld = neg.log_deg.to_dict(); m_idx = []
            for v in sorted(p_sub.log_deg.to_numpy()):
                if not avail: break
                b = min(avail, key=lambda i: abs(nld[i] - v)); avail.remove(b); m_idx.append(b)
            idx_sets[sname] = (p_sub.index.to_numpy(), np.array(m_idx, dtype=int), neg.index.to_numpy())
        for m in METHODS:
            dp = pd.read_csv(ROOT / "locked_predictions/A" / m / unit / "test_1x.tsv", sep="\t", float_precision="round_trip")
            assert len(dp) == len(truth), (m, unit, len(dp), len(truth))
            if {"mirna_node", "ensg"} <= set(dp.columns):
                assert (dp.mirna_node.values == truth.mirna_node.values).all() and (dp.ensg.values == truth.ensg.values).all(), (m, unit)
            sc = dp.score.to_numpy()
            for sname, (p_idx, n_idx, all_neg) in idx_sets.items():
                if len(p_idx) < 5: continue
                y = np.r_[np.ones(len(p_idx)), np.zeros(len(n_idx))]
                matched.append({"setting": setting, "fold": fold, "stratum": sname, "method": m, "n_pos": len(p_idx),
                                "n_neg_matched": len(n_idx), "AUROC_deg_matched": auroc(y, np.r_[sc[p_idx], sc[n_idx]])})
                y2 = np.r_[np.ones(len(p_idx)), np.zeros(len(all_neg))]
                shared.append({"setting": setting, "fold": fold, "stratum": sname, "method": m, "n_pos": len(p_idx),
                               "n_neg": len(all_neg), "AUROC_shared_neg": auroc(y2, np.r_[sc[p_idx], sc[all_neg]])})
    print("done", setting, flush=True)

pd.DataFrame(diag).to_csv(OUT / "B4b_pmid_stratum_degree_diagnostic.tsv", sep="\t", index=False)
md = pd.DataFrame(matched); md.to_csv(OUT / "B4b_pmid_stratum_deg_matched_by_fold.tsv", sep="\t", index=False)
sh = pd.DataFrame(shared); sh.to_csv(OUT / "B4b_pmid_stratum_shared_neg_by_fold.tsv", sep="\t", index=False)
agg = lambda d, c: d.groupby(["stratum", "setting", "method"], sort=True)[c].agg(["mean", "std", "count"]).reset_index()
agg(md, "AUROC_deg_matched").to_csv(OUT / "B4b_pmid_stratum_deg_matched_summary.tsv", sep="\t", index=False)
agg(sh, "AUROC_shared_neg").to_csv(OUT / "B4b_pmid_stratum_shared_neg_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 250)
for name, d, c in (("SHARED NEGATIVES (should reproduce Table S18 Panel A)", sh, "AUROC_shared_neg"), ("DEGREE-MATCHED", md, "AUROC_deg_matched")):
    t = agg(d, c); t = t[t.setting.isin(["warm", "blind_miRNA"])]
    print("\n===", name)
    print(t.pivot_table(index=["stratum", "setting"], columns="method", values="mean").round(3).to_string())
