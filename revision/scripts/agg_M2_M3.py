"""Aggregate M2 matched-features and M3 ablation (+ S3a K_MAX) per-unit JSONs into clean summary TSVs."""
import json
from pathlib import Path
import pandas as pd


def agg_m2():
    out = Path("/root/autodl-tmp/rev_outputs/M2_matched_features")
    rows = []
    for p in sorted((out / "units").glob("*.json")):
        if "sanity_" in p.name:
            continue
        rows.extend(json.loads(p.read_text()))
    if not rows:
        print("[AGG M2] No unit files found.")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "M2_matched_features_by_fold.tsv", sep="\t", index=False)
    metrics = ["AUROC", "AP", "MCC", "F1"]
    summ = df.groupby(["method", "condition", "protocol", "use_context", "ratio", "setting"], sort=True)[metrics].agg(["mean", "std"]).reset_index()
    summ.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in summ.columns]
    summ.to_csv(out / "M2_matched_features_summary.tsv", sep="\t", index=False)
    print(f"[AGG M2] {len(df)} fold-rows ({len(df)//2} units) -> {out / 'M2_matched_features_summary.tsv'}")
    print(summ[summ["ratio"] == 1][["method", "condition", "setting", "AUROC_mean", "AUROC_std", "AP_mean"]].to_string(index=False))


def agg_m3(sub="M3_ablation", prefix="M3_ablation"):
    out = Path("/root/autodl-tmp/rev_outputs") / sub
    if not (out / "units").exists():
        return
    rows = []
    for p in sorted((out / "units").glob("*.json")):
        rows.extend(json.loads(p.read_text()))
    if not rows:
        print(f"[AGG {sub}] No unit files found.")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{prefix}_by_fold.tsv", sep="\t", index=False)
    metrics = ["AUROC", "AP", "MCC", "F1"]
    summ = df.groupby(["variant", "ratio", "setting"], sort=True).agg(
        n_folds=("AUROC", "size"),
        n_params=("n_params", "first"),
        seconds_mean=("seconds", "mean"),
        AUROC_mean=("AUROC", "mean"),
        AUROC_std=("AUROC", "std"),
        AP_mean=("AP", "mean"),
        AP_std=("AP", "std"),
        MCC_mean=("MCC", "mean"),
        F1_mean=("F1", "mean"),
    ).reset_index()
    summ.to_csv(out / f"{prefix}_summary.tsv", sep="\t", index=False)
    print(f"\n[AGG {sub}] {len(df)} fold-rows ({len(df)//2} units) -> {out / f'{prefix}_summary.tsv'}")
    piv = summ[summ["ratio"] == 1].pivot(index="variant", columns="setting", values="AUROC_mean")
    if not piv.empty:
        piv["mean_4settings"] = piv.mean(axis=1)
        print(piv.round(4).to_string())


if __name__ == "__main__":
    agg_m2()
    agg_m3("M3_ablation", "M3_ablation")
    agg_m3("S3a_kmax", "S3a_kmax")
