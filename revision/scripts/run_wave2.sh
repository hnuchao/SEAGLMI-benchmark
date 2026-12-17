#!/bin/bash
set -eo pipefail
export PATH="/root/miniconda3/bin:$PATH"
LOGDIR="/root/autodl-tmp/rev_work/logs"
mkdir -p "$LOGDIR"

echo "=== WAVE 2 START $(date) ==="

echo "--- Stage 2A: M2 SEAGLMI matched features (40 folds, 4 parallel workers) ---"
for i in 0 1 2 3; do
  python -u /root/autodl-tmp/rev_scripts/exp_M2_matched_features.py \
    --methods seaglmi --shard $i --nshards 4 > "$LOGDIR/M2_seaglmi_s${i}.log" 2>&1 &
done
wait
echo "--- Stage 2A DONE $(date) ---"
python -u /root/autodl-tmp/rev_scripts/agg_M2_M3.py

echo "--- Stage 2B: M3 SEAGLMI 7-variant ablations (140 folds, 4 parallel workers) ---"
for i in 0 1 2 3; do
  python -u /root/autodl-tmp/rev_scripts/exp_M3_ablation.py \
    --variants full_ref,no_pairmap,no_biophys,no_global,no_attn,no_agg,global_only \
    --shard $i --nshards 4 > "$LOGDIR/M3_abl_s${i}.log" 2>&1 &
done
wait
echo "--- Stage 2B DONE $(date) ---"
python -u /root/autodl-tmp/rev_scripts/agg_M2_M3.py

echo "--- Stage 2C: S3a K_MAX=12 and K_MAX=48 sensitivity (40 folds, 4 parallel workers) ---"
for K in 12 48; do
  for i in 0 1 2 3; do
    SEAGLMI_KMAX=$K python -u /root/autodl-tmp/rev_scripts/exp_M3_ablation.py \
      --variants full_ref --tag-prefix "K${K}_" \
      --out /root/autodl-tmp/rev_outputs/S3a_kmax \
      --shard $i --nshards 4 > "$LOGDIR/S3a_K${K}_s${i}.log" 2>&1 &
  done
  wait
done
echo "--- Stage 2C DONE $(date) ---"
python -u /root/autodl-tmp/rev_scripts/agg_M2_M3.py

echo "=== WAVE 2 ALL COMPLETE $(date) ==="
