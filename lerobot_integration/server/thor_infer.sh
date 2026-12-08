#!/usr/bin/env bash
# No-drive inference smoke on Jetson Thor. PREPARED, NOT RUN.
# Thor access, environment install, job execution and copying a checkpoint / dataset to Thor each
# need a separate user approval. Thor has no robot connection here: frames come from the dataset
# and the actions are only checked (24-D, finite) and timed. It never sends anything.
#
#   CKPT=/data/d1/ckpt/act_smoke/pretrained_model DATA_ROOT=/data/d1/october_real_smoke ./thor_infer.sh
set -euo pipefail

CKPT=${CKPT:?checkpoint pretrained_model directory}
DATA_ROOT=${DATA_ROOT:?LeRobot dataset root}
OUT=${OUT:-$(dirname "$CKPT")/thor_offline_infer.json}

{
  echo "=== $(date '+%F %T') $(uname -a)"
  cat /etc/nv_tegra_release 2>/dev/null || true
  python -c "import lerobot, torch; print('lerobot', lerobot.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"
} | tee "${OUT%.json}.env.txt"

python -m lerobot_integration.offline_infer --ckpt "$CKPT" --dataset "$DATA_ROOT" \
  --device cuda --frames "${FRAMES:-100}" --out "$OUT"
