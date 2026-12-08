#!/usr/bin/env bash
# D1-L1 training on the internal A6000 48GB x 7 server. PREPARED, NOT RUN.
# Server access, environment install, GPU allocation / job execution and moving the dataset or
# checkpoints each need a separate user approval (docs/D1-L1-OFFLINE-01.md "별도 승인").
#
#   POLICY=act     DATA_ROOT=/data/d1/october_real_smoke OUT=/data/d1/runs/act_smoke STEPS=200 ./train.sh
#   POLICY=smolvla DATA_ROOT=... OUT=... STEPS=200 \
#     RENAME_MAP='{"observation.images.data": "observation.images.<key from smolvla_base config.json>"}' ./train.sh
#
# First run on a new server: STEPS=200 (smoke: loss finite, checkpoint written, offline_infer passes).
# GPUS>1 launches through accelerate (lerobot-train uses an Accelerator); batch is per GPU.
set -euo pipefail

POLICY=${POLICY:?act or smolvla}
DATA_ROOT=${DATA_ROOT:?LeRobot dataset root on the server}
OUT=${OUT:?new output directory (must not exist)}
REPO_ID=${REPO_ID:-local/$(basename "$DATA_ROOT")}
STEPS=${STEPS:-200}
GPUS=${GPUS:-1}
SAVE_FREQ=${SAVE_FREQ:-$STEPS}
[[ -e "$OUT" ]] && { echo "$OUT exists" >&2; exit 1; }

case "$POLICY" in
  act)
    args=(--policy.type=act --batch_size="${BATCH:-8}")
    ;;
  smolvla)
    # The base checkpoint's camera keys must be read from its config.json before the first run;
    # every dataset camera is renamed to one of them (unused base cameras: --policy.empty_cameras).
    RENAME_MAP=${RENAME_MAP:?JSON dataset camera key -> smolvla_base camera key}
    args=(--policy.path=lerobot/smolvla_base --batch_size="${BATCH:-32}" --rename_map="$RENAME_MAP")
    ;;
  *) echo "unknown POLICY $POLICY" >&2; exit 1 ;;
esac

common=(
  --dataset.repo_id="$REPO_ID" --dataset.root="$DATA_ROOT"
  --policy.device=cuda --policy.push_to_hub=false --wandb.enable=false
  --steps="$STEPS" --save_freq="$SAVE_FREQ" --log_freq=10 --eval_freq=0
  --num_workers="${WORKERS:-8}" --output_dir="$OUT"
)

{
  echo "=== $(date '+%F %T') POLICY=$POLICY GPUS=$GPUS"
  python -c "import lerobot, torch; print('lerobot', lerobot.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
} | tee "${OUT}.env.txt"

if [[ "$GPUS" -gt 1 ]]; then
  accelerate launch --multi_gpu --num_processes="$GPUS" "$(command -v lerobot-train)" "${args[@]}" "${common[@]}" 2>&1 | tee "${OUT}.log"
else
  lerobot-train "${args[@]}" "${common[@]}" 2>&1 | tee "${OUT}.log"
fi

python -m lerobot_integration.offline_infer --ckpt "$OUT/checkpoints/last/pretrained_model" \
  --dataset "$DATA_ROOT" --repo-id "$REPO_ID" --device cuda --out "$OUT/offline_infer_cuda.json"
