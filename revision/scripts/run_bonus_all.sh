#!/bin/bash
set -eo pipefail
export PATH="/root/miniconda3/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
LOGDIR="/root/autodl-tmp/rev_work/logs"
mkdir -p "$LOGDIR"

echo "=== BONUS SUITE START $(date) ==="

# B3 + B4 (CPU, ~15s) and B1 SiteGBDT_NC (CPU, ~30s) and B2 release-disjoint (1 GPU worker, ~2 min)
python -u /root/autodl-tmp/rev_scripts/exp_B3_B4_params_degree_strata.py > "$LOGDIR/B3_B4.log" 2>&1 &
PID_B34=$!

python -u /root/autodl-tmp/rev_scripts/exp_B2_release_disjoint.py > "$LOGDIR/B2_release_disjoint.log" 2>&1 &
PID_B2=$!

# Pre-build raw_access_nc.parquet once (avoids race), then run SiteGBDT_NC (CPU) + SEAGLMI_NC (8 GPU workers)
python -u - << 'PYEOF'
import os, sys
os.environ["SEAGLMI_NC"] = "1"
sys.path.insert(0, "/root/autodl-tmp/rev_scripts")
import exp_B1_noncanonical as b1, torch
b1.NCSiteInputs(torch.device("cpu"))
print("raw_access_nc.parquet cache ready!", flush=True)
PYEOF

python -u /root/autodl-tmp/rev_scripts/exp_B1_noncanonical.py --method sitegbdt_nc > "$LOGDIR/B1_sitegbdt_nc.log" 2>&1 &
PID_B1G=$!

for i in $(seq 0 7); do
  python -u /root/autodl-tmp/rev_scripts/exp_B1_noncanonical.py --method seaglmi_nc --shard $i --nshards 8 > "$LOGDIR/B1_seaglmi_nc_w${i}.log" 2>&1 &
done
wait $PID_B34 $PID_B2 $PID_B1G
wait
echo "--- B1 + B2 + B3 + B4 DONE $(date) ---"

# B5: Window sensitivity 20/12 and 45/25 (40 folds total, 10 parallel GPU workers)
for spec in "w20_12:20:12" "w45_25:45:25"; do
  TAG="${spec%%:*}"
  REST="${spec#*:}"
  UP="${REST%%:*}"
  DN="${REST#*:}"
  for i in $(seq 0 9); do
    SEAGLMI_WIN_UP=$UP SEAGLMI_WIN_DN=$DN python -u /root/autodl-tmp/rev_scripts/exp_B5_windows.py \
      --tag "$TAG" --shard $i --nshards 10 > "$LOGDIR/B5_${TAG}_w${i}.log" 2>&1 &
  done
  wait
done
echo "--- B5 DONE $(date) ---"

# Aggregate B1 and B5
python -u - << 'PYEOF'
import json
from pathlib import Path
import pandas as pd

# Aggregate B1
b1_dir = Path("/root/autodl-tmp/rev_outputs/B1_noncanonical")
rows = []
for p in sorted((b1_dir / "units").glob("*.json")):
    rows.extend(json.loads(p.read_text()))
df1 = pd.DataFrame(rows)
df1.to_csv(b1_dir / "B1_noncanonical_by_fold.tsv", sep="\t", index=False)
s1 = df1.groupby(["method", "ratio", "setting"], sort=True)[["AUROC", "AP", "MCC", "F1"]].agg(["mean", "std"]).reset_index()
s1.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in s1.columns]
s1.to_csv(b1_dir / "B1_noncanonical_summary.tsv", sep="\t", index=False)
print("=== B1 NON-CANONICAL SUMMARY (1:1 AUROC) ===")
piv1 = s1[s1["ratio"] == 1].pivot(index="method", columns="setting", values="AUROC_mean")
piv1["mean_4settings"] = piv1.mean(axis=1)
print(piv1.round(4).to_string())

# Aggregate B5
b5_dir = Path("/root/autodl-tmp/rev_outputs/B5_windows")
rows5 = []
for p in sorted((b5_dir / "units").glob("*.json")):
    rows5.extend(json.loads(p.read_text()))
df5 = pd.DataFrame(rows5)
df5.to_csv(b5_dir / "B5_windows_by_fold.tsv", sep="\t", index=False)
s5 = df5.groupby(["variant", "ratio", "setting"], sort=True)[["AUROC", "AP", "MCC", "F1"]].agg(["mean", "std"]).reset_index()
s5.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in s5.columns]
s5.to_csv(b5_dir / "B5_windows_summary.tsv", sep="\t", index=False)
print("\n=== B5 WINDOW SENSITIVITY SUMMARY (1:1 AUROC) ===")
piv5 = s5[s5["ratio"] == 1].pivot(index="variant", columns="setting", values="AUROC_mean")
piv5["mean_4settings"] = piv5.mean(axis=1)
print(piv5.round(4).to_string())
PYEOF

echo "=== BONUS SUITE ALL COMPLETE $(date) ==="
