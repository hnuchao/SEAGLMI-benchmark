"""M2: Matched feature sets (R3 Major 2).
Trains the 3 learned site models (seaglmi, sitegbdt, pairfeat_gbdt) under:
  1) strict_plus_ctx  : strict protocol WITH the 14 node-context (+3 coop for seaglmi) features
  2) standard_no_ctx  : standard protocol WITHOUT node-context / coop features
Also supports --variant sanity_strict_warm0 to verify 1-fold baseline reproduction.
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path
from types import SimpleNamespace

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, "/root/lmi_bench/baselines")
sys.path.insert(0, "/root/lmi_bench/revision/repair_screened_20261024")

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)

import train_runtime as tr
import sea_deterministic_pool_20261025 as sea_pool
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


def run_one(method, cond_name, protocol, use_ctx, setting, fold_idx, pre, out_dir):
    unit_id = f"{setting}{'_u' if protocol == 'standard' else ''}/seed0/fold{fold_idx}"
    tag = f"{method}__{cond_name}__{setting}__fold{fold_idx}"
    res_file = out_dir / "units" / f"{tag}.json"
    if res_file.exists():
        return json.loads(res_file.read_text())

    t0 = time.monotonic()
    fold = SimpleFold(unit_id)
    tr_df, va_df = fold.data["train"], fold.data["val"]
    d = pre.fit_anchor(fold) if pre is not None else None

    if method == "seaglmi":
        import seaglmi2_run as m
        m.TrainNegSampler = fold.fixed_sampler()
        args_ns = SimpleNamespace(
            no_pairmap=False, no_biophys=False, no_global=False, no_attn=False,
            no_agg=False, no_sites=False,
            deg_prior=use_ctx, nbr=use_ctx, expr=use_ctx, coop=use_ctx, neg_ratio=2,
        )
        model, best_val, epochs = m.train_one(fold.data, d, fold.known, d.device, args_ns, 7)
        val_score = m.predict(model, d, va_df)[0]
        predict_fn = lambda df: m.predict(model, d, df)[0]
    else:
        import simple_baselines as sb
        from site_utils import pair_matrix
        def ctx(df, training):
            return np.concatenate([d.degrees(df, training), d.nbr_feats(df, training), d.expr_feats(df)], 1)
        if method == "sitegbdt":
            def gc(s): return (s.upper().count("G") + s.upper().count("C")) / max(len(s), 1)
            def base_X(df):
                b = pair_matrix(df, d.agg_idx, d.len, d.agg_def)
                e = np.array([[gc(sb.MSEQ[m]), gc(sb.MSEQ[m][1:8]), len(sb.MSEQ[m]), gc(sb.LSEQ[l])]
                              for m, l in zip(df.mirna_node, df.ensg)], dtype=np.float32)
                return np.concatenate([b, e], 1)
        else:
            base_X = sb.pair_features

        Xtr, Xv = base_X(tr_df), base_X(va_df)
        if use_ctx:
            Xtr = np.concatenate([Xtr, ctx(tr_df, True)], 1)
            Xv = np.concatenate([Xv, ctx(va_df, False)], 1)
        model = HistGradientBoostingClassifier(
            max_iter=500 if method == "sitegbdt" else 300,
            learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
            random_state=0, early_stopping=False,
        )
        model.fit(Xtr, tr_df.label)
        epochs = 300
        if method == "sitegbdt":
            trace = [float(roc_auc_score(va_df.label, p[:, 1])) for p in model.staged_predict_proba(Xv)]
            epochs = int(np.argmax(trace)) + 1
            model.set_params(max_iter=epochs)
            model.fit(Xtr, tr_df.label)
        val_score = model.predict_proba(Xv)[:, 1]
        best_val = float(roc_auc_score(va_df.label, val_score))
        def predict_fn(df):
            x = base_X(df)
            if use_ctx:
                x = np.concatenate([x, ctx(df, False)], 1)
            return model.predict_proba(x)[:, 1]

    th = tr.threshold(va_df.label, val_score)
    rows = []
    for rtag in ["1x", "10x"]:
        truth = pd.read_csv(tr.ROOT / "evaluation_truth" / unit_id / f"test_{rtag}.tsv", sep="\t")
        scores = np.asarray(predict_fn(truth[["mirna_node", "ensg"]])).ravel()
        met = eval_metrics(truth.label.to_numpy(), scores, th)
        rows.append({
            "method": method,
            "condition": cond_name,
            "protocol": protocol,
            "use_context": use_ctx,
            "setting": setting,
            "fold": fold_idx,
            "ratio": 10 if rtag == "10x" else 1,
            "best_val_auc": float(best_val),
            "epochs_or_iter": int(epochs),
            "seconds": round(time.monotonic() - t0, 2),
            **met,
        })
    res_file.parent.mkdir(parents=True, exist_ok=True)
    res_file.write_text(json.dumps(rows, indent=2))
    print(f"[M2] {tag} val={best_val:.4f} test1x={rows[0]['AUROC']:.4f} ({rows[0]['seconds']:.1f}s)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="seaglmi,sitegbdt,pairfeat_gbdt")
    ap.add_argument("--conditions", default="strict_plus_ctx,standard_no_ctx")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--sanity-only", action="store_true")
    ap.add_argument("--out", default="/root/autodl-tmp/rev_outputs/M2_matched_features")
    args = ap.parse_args()

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sea_pool.install()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.sanity_only:
        pre = TrainingSiteInputs(torch.device("cuda:0"))
        rows = run_one("seaglmi", "sanity_strict_baseline", "strict", False, "warm", 0, pre, out_dir)
        print("SANITY RESULT:", json.dumps(rows[0], indent=2))
        return

    cond_map = {
        "strict_plus_ctx": ("strict", True),
        "standard_no_ctx": ("standard", False),
    }
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]

    jobs = []
    for m in methods:
        for c in conds:
            proto, use_ctx = cond_map[c]
            for s in SETTINGS:
                for f in range(5):
                    jobs.append((m, c, proto, use_ctx, s, f))

    my_jobs = [j for i, j in enumerate(jobs) if i % args.nshards == args.shard]
    print(f"[M2] shard {args.shard}/{args.nshards}: {len(my_jobs)}/{len(jobs)} jobs", flush=True)

    need_gpu = any(j[0] == "seaglmi" for j in my_jobs)
    pre = TrainingSiteInputs(torch.device("cuda:0" if need_gpu else "cpu"))
    for (m, c, proto, use_ctx, s, f) in my_jobs:
        run_one(m, c, proto, use_ctx, s, f, pre, out_dir)

    if args.nshards == 1 or args.shard == 0:
        # Aggregate whatever is complete so far
        unit_files = sorted((out_dir / "units").glob("*.json"))
        all_rows = []
        for uf in unit_files:
            if "sanity_" in uf.name:
                continue
            all_rows.extend(json.loads(uf.read_text()))
        if all_rows:
            df = pd.DataFrame(all_rows)
            df.to_csv(out_dir / "M2_matched_features_by_fold.tsv", sep="\t", index=False)
            metrics = ["AUROC", "AP", "MCC", "F1"]
            summ = df.groupby(["method", "condition", "protocol", "use_context", "ratio", "setting"], sort=True)[metrics].agg(["mean", "std"]).reset_index()
            summ.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in summ.columns]
            summ.to_csv(out_dir / "M2_matched_features_summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
