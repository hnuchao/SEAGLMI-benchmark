"""B1: Non-canonical candidate sites (canonical + GU-seed + comp-mm) on the 1,525-pair screened benchmark (R1 Major 2 & 6).
Runs SEAGLMI (NC) and SiteGBDT (NC) across all 4 strict settings x 5 folds, using role-specific access imputation from sites_nc.parquet.
"""
import argparse, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

os.environ["SEAGLMI_NC"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, "/root/lmi_bench/baselines")
sys.path.insert(0, "/root/lmi_bench/revision/repair_screened_20261024")

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

import train_runtime as tr
import sea_deterministic_pool_20261025 as sea_pool
import seaglmi2_run as sm
import simple_baselines as sb
import site_utils as su

SETTINGS = ["warm", "blind_lncRNA", "blind_miRNA", "blind_both"]


class SimpleFold:
    def __init__(self, ident):
        plan = json.loads((tr.CODE / "EXPERIMENT_REPAIR_SCREENED_LOCK_20261024.json").read_text())
        self.unit = next(u for u in plan["A_units"] if u["id"] == ident)
        self.ident = ident
        self.path = tr.ROOT / "anchor_inputs" / ident
        self.data = {s: pd.read_csv(self.path / f"{s}.tsv", sep="\t") for s in ["train", "val"]}
        self.known = tr.pairset(pd.read_csv(self.path / "visible_known_base.tsv", sep="\t"))

    def fixed_sampler(self):
        negative = self.data["train"].query("label==0").copy()
        class FixedSampler:
            def __init__(self, *a, **kw): pass
            def sample(self, requested_ratio=1): return negative.copy()
        return FixedSampler


class NCSiteInputs:
    def __init__(self, device):
        self.data = sm.Data(device)
        cache = Path("/root/autodl-tmp/rev_outputs/B1_noncanonical/raw_access_nc.parquet")
        cache.parent.mkdir(parents=True, exist_ok=True)
        if cache.exists():
            raw = pd.read_parquet(cache)
        else:
            s = pd.read_parquet(sm.RESULTS / "features/sites_nc.parquet",
                                columns=["mirna_node", "ensg", "type", "duplex_dG", "access"])
            s["type_rank"] = s.type.map(su.TYPES.index)
            g = s.groupby(["mirna_node", "ensg"]).access.agg(["sum", "count", "max", "size"])
            best = s.sort_values(["type_rank", "duplex_dG"]).groupby(["mirna_node", "ensg"]).head(1)
            g["best_access_raw"] = best.set_index(["mirna_node", "ensg"]).access
            raw = g.reset_index()
            raw.to_parquet(cache, index=False)
        self.raw = raw.set_index(["mirna_node", "ensg"])
        self.raw_index = list(self.raw.index)

    def fit_anchor(self, fold):
        d = self.data
        tr_df = fold.data["train"]
        obs = self.raw.reindex(pd.MultiIndex.from_tuples(list(zip(tr_df.mirna_node, tr_df.ensg)))).fillna({"sum": 0, "count": 0})
        cnt = int(obs["count"].sum())
        mu = float(obs["sum"].sum()) / cnt if cnt else 0.0
        acc_idx = len(su.TYPES) + su.NUM.index("access")
        for feat, win, rank in d.sites.values():
            miss = feat[:, -1] == 1
            feat[miss, acc_idx] = mu
        raw = self.raw
        miss = raw["size"].to_numpy() - raw["count"].to_numpy()
        mean = (raw["sum"].to_numpy() + miss * mu) / raw["size"].to_numpy()
        mx = np.where(raw["count"].to_numpy() > 0, raw["max"].to_numpy(), mu)
        mx = np.where(miss > 0, np.maximum(mx, mu), mx)
        best = raw.best_access_raw.fillna(mu).to_numpy()
        indices = [su.AGG_COLS.index(c) for c in ["acc_mean", "acc_max", "best_access"]]
        for key, a, b, c in zip(self.raw_index, mean, mx, best):
            d.agg_idx[key][indices] = [a, b, c]
        X = su.pair_matrix(tr_df, d.agg_idx, d.len, d.agg_def)
        d.agg_mu = X.mean(0)
        d.agg_sd = X.std(0) + 1e-6
        d.set_degrees(tr_df, fold.unit["setting"])
        return d


def eval_m(y, score, th):
    thr = float(th) if isinstance(th, (float, int)) else (np.inf if th == "+inf" else -np.inf)
    b = score >= thr
    return {
        "AUROC": float(roc_auc_score(y, score)),
        "AP": float(average_precision_score(y, score)),
        "MCC": float(matthews_corrcoef(y, b)),
        "F1": float(f1_score(y, b, zero_division=0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["seaglmi_nc", "sitegbdt_nc"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="/root/autodl-tmp/rev_outputs/B1_noncanonical")
    args = ap.parse_args()

    torch.set_num_threads(1)
    if args.method == "seaglmi_nc":
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        sea_pool.install()

    out_dir = Path(args.out)
    (out_dir / "units").mkdir(parents=True, exist_ok=True)
    jobs = [(s, f) for s in SETTINGS for f in range(5)]
    my_jobs = [j for i, j in enumerate(jobs) if i % args.nshards == args.shard]
    pre = NCSiteInputs(torch.device("cuda:0" if args.method == "seaglmi_nc" else "cpu"))

    def gc(s): return (s.upper().count("G") + s.upper().count("C")) / max(len(s), 1)

    for setting, fold_idx in my_jobs:
        res_file = out_dir / "units" / f"{args.method}__{setting}__fold{fold_idx}.json"
        if res_file.exists():
            continue
        t0 = time.monotonic()
        unit_id = f"{setting}/seed0/fold{fold_idx}"
        fold = SimpleFold(unit_id)
        d = pre.fit_anchor(fold)
        tr_df, va_df = fold.data["train"], fold.data["val"]

        if args.method == "seaglmi_nc":
            sm.TrainNegSampler = fold.fixed_sampler()
            ns = SimpleNamespace(
                no_pairmap=False, no_biophys=False, no_global=False, no_attn=False,
                no_agg=False, no_sites=False, deg_prior=False, nbr=False, expr=False, coop=False, neg_ratio=2,
            )
            model, best_val, ep = sm.train_one(fold.data, d, fold.known, d.device, ns, 7)
            val_score = sm.predict(model, d, va_df)[0]
            pred_fn = lambda df: sm.predict(model, d, df)[0]
        else:
            def build_X(df):
                b = su.pair_matrix(df, d.agg_idx, d.len, d.agg_def)
                e = np.array([[gc(sb.MSEQ[m]), gc(sb.MSEQ[m][1:8]), len(sb.MSEQ[m]), gc(sb.LSEQ[l])]
                              for m, l in zip(df.mirna_node, df.ensg)], dtype=np.float32)
                return np.concatenate([b, e], 1)
            Xtr, Xv = build_X(tr_df), build_X(va_df)
            model = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, max_leaf_nodes=15,
                                                   l2_regularization=1.0, random_state=0, early_stopping=False)
            model.fit(Xtr, tr_df.label)
            trace = [float(roc_auc_score(va_df.label, p[:, 1])) for p in model.staged_predict_proba(Xv)]
            ep = int(np.argmax(trace)) + 1
            model.set_params(max_iter=ep)
            model.fit(Xtr, tr_df.label)
            val_score = model.predict_proba(Xv)[:, 1]
            best_val = float(roc_auc_score(va_df.label, val_score))
            pred_fn = lambda df: model.predict_proba(build_X(df))[:, 1]

        th = tr.threshold(va_df.label, val_score)
        rows = []
        for rtag in ["1x", "10x"]:
            truth = pd.read_csv(tr.ROOT / "evaluation_truth" / unit_id / f"test_{rtag}.tsv", sep="\t")
            sc = np.asarray(pred_fn(truth[["mirna_node", "ensg"]])).ravel()
            rows.append({
                "method": args.method, "setting": setting, "fold": fold_idx,
                "ratio": 10 if rtag == "10x" else 1, "best_val_auc": float(best_val),
                "epochs": int(ep), "seconds": round(time.monotonic() - t0, 2),
                **eval_m(truth.label.to_numpy(), sc, th),
            })
        res_file.write_text(json.dumps(rows, indent=2))
        print(f"[B1] {args.method} {setting} f{fold_idx}: val={best_val:.4f} test1x={rows[0]['AUROC']:.4f} ({rows[0]['seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
