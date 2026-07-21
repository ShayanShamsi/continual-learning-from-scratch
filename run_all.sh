#!/usr/bin/env bash
# Reproduce every experiment in the video, in order, then build the comparison.
#
#   bash run_all.sh            # run remotely on the GPU box, pull results back
#   bash run_all.sh --local    # run here (needs a CUDA GPU)
#
# Env knobs: STEPS (per stage), SEED, REMOTE, REMOTE_DIR.
set -euo pipefail

STEPS="${STEPS:-200}"
SEED="${SEED:-0}"
REMOTE="${REMOTE:-ubuntu@147.224.13.120}"
REMOTE_DIR="${REMOTE_DIR:-continual-learning}"
HERE="$(cd "$(dirname "$0")" && pwd)"

EXPERIMENTS=(
  "02_naive_sequential.py"
  "03_joint_upper_bound.py"
  "04_ewc.py --lam 1e6"
  "05_replay.py --buffer-size 500 --replay-k 4"
  "06_lwf.py --alpha 1.0 --batch-size 4"
  "07_lora_per_task.py --lr 1e-4"
  "09_what_did_it_forget.py"
)
# 10_ablations.py is NOT here on purpose: each sweep point trains the whole stream
# from scratch, so a 4-point sweep costs about as much as everything above combined.
# Run it deliberately:  python 10_ablations.py --sweep lr

run_local() {
  cd "$HERE"
  PY="./.venv/bin/python"; [[ -x "$PY" ]] || PY="python3"
  mkdir -p logs results
  $PY 00_data_explore.py --n-train 200 --n-eval 50 | tail -5
  for e in "${EXPERIMENTS[@]}"; do
    name="${e%%.py*}"
    echo ">>> $e"
    # shellcheck disable=SC2086
    $PY $e --steps "$STEPS" --seed "$SEED" 2>&1 | tee "logs/${name}.log" | grep -E "^(===|ACC|\[)" || true
  done
  $PY 08_compare.py | tee logs/08_compare.log
}

if [[ "${1:-}" == "--local" ]]; then
  run_local
  exit 0
fi

echo ">>> syncing to $REMOTE"
rsync -az --exclude '.venv' --exclude '__pycache__' --exclude '.git' \
  "$HERE/" "$REMOTE:$REMOTE_DIR/"

ssh "$REMOTE" "cd $REMOTE_DIR && STEPS=$STEPS SEED=$SEED bash run_all.sh --local"

echo ">>> pulling results back"
rsync -az "$REMOTE:$REMOTE_DIR/results/" "$HERE/results/"
rsync -az "$REMOTE:$REMOTE_DIR/logs/" "$HERE/logs/"
echo ">>> done — see results/comparison.png"
