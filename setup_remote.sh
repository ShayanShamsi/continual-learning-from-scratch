#!/usr/bin/env bash
# One-time setup of the training box. Safe to re-run.
#
#   bash setup_remote.sh              # set up the A10 over ssh
#   bash setup_remote.sh --local      # set up the machine you are on
set -euo pipefail

REMOTE="${REMOTE:-ubuntu@147.224.13.120}"
REMOTE_DIR="${REMOTE_DIR:-~/continual-learning}"

setup_here() {
  cd "$(dirname "$0")"
  python3 -m venv .venv 2>/dev/null || true
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install -q --upgrade pip
  # torch is already present system-wide on the GPU box; don't fight it.
  pip install -q --no-cache-dir -r requirements.txt
  python - <<'PY'
import torch, transformers, peft, datasets
print(f"torch        {torch.__version__}  cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu          {torch.cuda.get_device_name(0)}")
print(f"transformers {transformers.__version__}")
print(f"peft         {peft.__version__}")
print(f"datasets     {datasets.__version__}")
PY
}

if [[ "${1:-}" == "--local" ]]; then
  setup_here
  exit 0
fi

echo ">>> syncing code to $REMOTE:$REMOTE_DIR"
rsync -az --delete \
  --exclude '.venv' --exclude '__pycache__' --exclude '.git' --exclude 'results/adapters' \
  "$(dirname "$0")/" "$REMOTE:$REMOTE_DIR/"

echo ">>> installing on $REMOTE"
# Fully isolated venv: the box's system numpy/scipy are far too old for
# transformers, and --system-site-packages lets them shadow ours.
ssh "$REMOTE" "cd $REMOTE_DIR && python3 -m venv .venv && \
  ./.venv/bin/pip install -q --upgrade pip && \
  ./.venv/bin/pip install -q --no-cache-dir -r requirements.txt && \
  ./.venv/bin/python -c \"
import torch, transformers, peft, datasets
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')
print('transformers', transformers.__version__, '| peft', peft.__version__, '| datasets', datasets.__version__)
\""
echo ">>> done"
