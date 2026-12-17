#!/bin/bash
set -eo pipefail
export PATH="/root/miniconda3/bin:$PATH"
LOGDIR="/root/autodl-tmp/rev_work/logs"
mkdir -p "$LOGDIR"

echo "=== WAVE 1 START $(date) ==="
# Run CPU-only zero_train and M2 trees in parallel with GPU M1 -> M6
python -u /root/autodl-tmp/rev_scripts/exp_zero_train_all.py > "$LOGDIR/zero_train.log" 2>&1 &
PID_ZT=$!

python -u /root/autodl-tmp/rev_scripts/exp_M2_matched_features.py --methods sitegbdt,pairfeat_gbdt > "$LOGDIR/M2_trees.log" 2>&1 &
PID_TR=$!

(
  python -u /root/autodl-tmp/rev_scripts/exp_M1_isolation.py > "$LOGDIR/M1_isolation.log" 2>&1
  python -u /root/autodl-tmp/rev_scripts/exp_M6_screened_interp.py > "$LOGDIR/M6_interp.log" 2>&1
) &
PID_GPU=$!

wait $PID_ZT; RC_ZT=$?
wait $PID_TR; RC_TR=$?
wait $PID_GPU; RC_GPU=$?
echo "=== WAVE 1 DONE $(date) | RC_ZT=$RC_ZT RC_TR=$RC_TR RC_GPU=$RC_GPU ==="
echo "--- zero_train tail ---"; tail -n 25 "$LOGDIR/zero_train.log"
echo "--- M2_trees tail ---"; tail -n 15 "$LOGDIR/M2_trees.log"
echo "--- M1_isolation tail ---"; tail -n 25 "$LOGDIR/M1_isolation.log"
echo "--- M6_interp tail ---"; tail -n 25 "$LOGDIR/M6_interp.log"
