#!/bin/bash
set -eo pipefail
export PATH="/root/miniconda3/bin:$PATH"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
LOGDIR="/root/autodl-tmp/rev_work/logs"
mkdir -p "$LOGDIR"

echo "=== SETUP SYMLINKS FOR THIRD-PARTY BASELINES ==="
[ ! -e /root/baselines ] && ln -s /root/autodl-tmp/snapshot/third_party/baselines /root/baselines
[ ! -e /root/MPGK-LMI ] && ln -s /root/autodl-tmp/snapshot/third_party/MPGK-LMI /root/MPGK-LMI
ls -la /root/baselines /root/MPGK-LMI | head -n 10

echo "=== STAGE A: REMAINING 7 M1 METHODS (ISOLATED SUBPROCESSES) ==="
# Run fast CPU matrix methods + GPU graph/seq methods in parallel (4 at a time, zero CPU contention)
for m in slnpm_correct ndalma deeplmi spgnn; do
  python -u /root/autodl-tmp/rev_scripts/exp_M1_isolation.py --methods "$m" > "$LOGDIR/M1_${m}.log" 2>&1 &
done
wait
for m in hetgat_lmi_v2 mpgk_lmi tec_lncmir; do
  python -u /root/autodl-tmp/rev_scripts/exp_M1_isolation.py --methods "$m" > "$LOGDIR/M1_${m}.log" 2>&1 &
done
wait
python -u /root/autodl-tmp/rev_scripts/exp_M1_isolation.py --merge-only > "$LOGDIR/M1_merge.log" 2>&1
cat "$LOGDIR/M1_merge.log"

echo "=== STAGE B: WAIT FOR M2 SEAGLMI FINISH, THEN BOOST M3+S3a+O1 TO 10 PARALLEL GPU WORKERS ==="
# Wait for existing M2 shards to finish cleanly
while pgrep -f "exp_M2_matched_features.py" > /dev/null; do
  sleep 5
done
# Stop old 4-shard wave2 wrapper & any 4-shard M3 workers cleanly (completed units are already saved to json!)
pkill -f "run_wave2.sh" || true
pkill -f "exp_M3_ablation.py" || true
sleep 2
python -u /root/autodl-tmp/rev_scripts/agg_M2_M3.py

echo "--- M3: 7 variants x 20 folds = 140 folds (10 parallel GPU workers, 1 CPU thread each) ---"
NWORK=10
for i in $(seq 0 $((NWORK-1))); do
  python -u /root/autodl-tmp/rev_scripts/exp_M3_ablation.py \
    --variants full_ref,no_pairmap,no_biophys,no_global,no_attn,no_agg,global_only \
    --shard $i --nshards $NWORK > "$LOGDIR/M3_w${i}.log" 2>&1 &
done
wait
echo "--- M3 DONE $(date) ---"
python -u /root/autodl-tmp/rev_scripts/agg_M2_M3.py

echo "--- S3a: K_MAX=12 and K_MAX=48 (40 folds, 10 parallel GPU workers) ---"
for K in 12 48; do
  for i in $(seq 0 $((NWORK-1))); do
    SEAGLMI_KMAX=$K python -u /root/autodl-tmp/rev_scripts/exp_M3_ablation.py \
      --variants full_ref --tag-prefix "K${K}_" \
      --out /root/autodl-tmp/rev_outputs/S3a_kmax \
      --shard $i --nshards $NWORK > "$LOGDIR/S3a_K${K}_w${i}.log" 2>&1 &
  done
  wait
done
echo "--- S3a DONE $(date) ---"
python -u /root/autodl-tmp/rev_scripts/agg_M2_M3.py
echo "=== BOOST ALL COMPLETE $(date) ==="
