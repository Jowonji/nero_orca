#!/usr/bin/env bash
# D1 training smoke on the internal A6000 server. The USER runs it (A6000_RUNBOOK.md); no agent
# runs or connects to the server. Prepared and checked on the dev PC with DEVICE=cpu only.
#
#   ACT     POLICY=act     GPU_IDS=<the one allocated id> DATA_ROOT=<work>/data/<name> OUT=<work>/runs/act_smoke STEPS=200 \
#             bash train.sh
#   SmolVLA POLICY=smolvla GPU_IDS=<id> SMOLVLA_PATH=<approved local smolvla_base dir> DATA_ROOT=... OUT=... STEPS=200 \
#             RENAME_MAP='{"observation.images.global_rgb": "observation.images.<base key>", ...}' bash train.sh
#
# DEVICE=cuda: CUDA_VISIBLE_DEVICES must already be set by the scheduler (or by the user per the
# approval) and is never changed; GPU_IDS must equal it (common.sh validate_gpu_allocation). Nothing
# picks a GPU for you. Run gpu_check.sh in the same shell / allocation first. An incomplete D1
# recording (not finalized) is refused before training (python -m lerobot_integration.contract). Nothing existing is overwritten (OUT and its sidecars).
# Single GPU only (initial smoke scope): GPU_IDS / CUDA_VISIBLE_DEVICES must name exactly one GPU;
# multi-GPU (accelerate) is a follow-up item and GPUS other than 1 is refused. HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1
# always: models come from SMOLVLA_PATH and the approved HF_HOME cache only. ACT uses a small config and no ImageNet backbone
# unless ACT_PRESET=default / ACT_BACKBONE=ResNet18_Weights.IMAGENET1K_V1 (needs those weights).
# Evidence: ${OUT}.env.txt (code SHA, versions, GPU), ${OUT}.log, ${OUT}.ckpt_sha256.txt,
# $OUT/offline_infer_<device>.json. Every step fails the script on error (set -e + pipefail).
set -euo pipefail

POLICY=${POLICY:?act or smolvla}
DATA_ROOT=${DATA_ROOT:?LeRobot dataset root on the server}
OUT=${OUT:?new output directory (must not exist)}
DEVICE=${DEVICE:-cuda}
REPO_ID=${REPO_ID:-local/$(basename "$DATA_ROOT")}
STEPS=${STEPS:-200}
GPUS=${GPUS:-1}
SAVE_FREQ=${SAVE_FREQ:-$STEPS}
INFER_FRAMES=${INFER_FRAMES:-50}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # models only from the approved local path / cache
CODE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=common.sh
source "$CODE_ROOT/lerobot_integration/server/common.sh"
require_new "$OUT" "${OUT}.env.txt" "${OUT}.log" "${OUT}.ckpt_sha256.txt"
[[ -f "$DATA_ROOT/meta/info.json" ]] || die "$DATA_ROOT is not a LeRobot dataset root"
PYTHONPATH="$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}" python -B -m lerobot_integration.contract "$DATA_ROOT" \
  || die "$DATA_ROOT refused before loading (see above)"
[[ "$STEPS" =~ ^[0-9]+$ ]] || die "STEPS must be an integer"
[[ "$GPUS" == 1 ]] || die "GPUS=$GPUS: the initial smokes support a single GPU only (multi-GPU / accelerate is a follow-up item)"

export PYTHONPATH="$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
CODE_SHA=$(cat "$CODE_ROOT/CODE_SHA" 2>/dev/null || git -C "$CODE_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)

case "$DEVICE" in
  cuda)
    GPU_IDS=${GPU_IDS:?the one allocated GPU id, e.g. 3}
    validate_gpu_allocation "$GPU_IDS"   # CUDA_VISIBLE_DEVICES is inherited unchanged
    require_single_gpu "$GPU_IDS"
    ;;
  cpu) export CUDA_VISIBLE_DEVICES="" ;;   # dev-PC script check only: hides every GPU, never widens
  *) die "DEVICE must be cuda or cpu" ;;
esac

case "$POLICY" in
  act)
    if [[ "${ACT_BACKBONE:-null}" != null ]]; then  # torchvision would download it if not cached
      [[ -n "${TORCH_HOME:-}" ]] && compgen -G "$TORCH_HOME/hub/checkpoints/resnet18-*.pth" >/dev/null \
        || die "ACT_BACKBONE needs TORCH_HOME set to the approved cache holding hub/checkpoints/resnet18-*.pth"
    fi
    args=(--policy.type=act --batch_size="${BATCH:-8}"
          --policy.pretrained_backbone_weights="${ACT_BACKBONE:-null}")
    if [[ "${ACT_PRESET:-small}" == small ]]; then
      args+=(--policy.chunk_size=10 --policy.n_action_steps=10 --policy.dim_model=64 --policy.n_heads=2
             --policy.dim_feedforward=128 --policy.n_encoder_layers=1 --policy.n_decoder_layers=1)
    fi
    ;;
  smolvla)
    # Read the base checkpoint's camera keys first (env_check.sh MODEL_DIR=...): every dataset view
    # is renamed to one base key; unused base cameras: EXTRA_ARGS=--policy.empty_cameras=<n>.
    SMOLVLA_PATH=${SMOLVLA_PATH:?approved local smolvla_base directory (no Hub download)}
    RENAME_MAP=${RENAME_MAP:?JSON dataset camera key -> smolvla_base camera key}
    validate_smolvla_path "$SMOLVLA_PATH"
    python -c "import json,sys; m=json.loads(sys.argv[1]); assert isinstance(m, dict) and m" "$RENAME_MAP" \
      || die "RENAME_MAP is not a non-empty JSON object"
    args=(--policy.path="$SMOLVLA_PATH" --batch_size="${BATCH:-8}" --rename_map="$RENAME_MAP")
    ;;
  *) echo "unknown POLICY $POLICY" >&2; exit 1 ;;
esac
read -r -a extra <<<"${EXTRA_ARGS:-}"

common=(
  --dataset.repo_id="$REPO_ID" --dataset.root="$DATA_ROOT"
  --policy.device="$DEVICE" --policy.push_to_hub=false --wandb.enable=false
  --steps="$STEPS" --save_freq="$SAVE_FREQ" --log_freq="${LOG_FREQ:-10}" --eval_freq=0
  --num_workers="${WORKERS:-4}" --output_dir="$OUT"
)

mkdir -p "$(dirname "$OUT")"
{
  echo "=== $(date '+%F %T') POLICY=$POLICY DEVICE=$DEVICE GPUS=$GPUS CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-}"
  echo "code_sha $CODE_SHA"
  echo "data_root $DATA_ROOT repo_id $REPO_ID steps $STEPS"
  python -c "import lerobot, torch; print('lerobot', lerobot.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
  python -c "import importlib.metadata as m; print('transformers', m.version('transformers'))" 2>/dev/null || echo "transformers not installed"
  if [[ "$DEVICE" == cuda ]]; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
  fi
  echo "command: lerobot-train ${args[*]} ${extra[*]} ${common[*]}"
} 2>&1 | tee "${OUT}.env.txt"

lerobot-train "${args[@]}" "${extra[@]}" "${common[@]}" 2>&1 | tee "${OUT}.log"   # single process, single GPU

python - "${OUT}.log" <<'PY'   # finite logged losses, else fail
import math, re, sys
losses = [float(x) for x in re.findall(r"step:\S+ .*?loss:([-\d.eE+naif]+)", open(sys.argv[1], errors="replace").read())]
print(f"logged losses: n={len(losses)} first={losses[:1]} last={losses[-1:]}")
sys.exit(0 if losses and all(map(math.isfinite, losses)) else "no finite loss logged (LOG_FREQ <= STEPS?)")
PY
CK="$OUT/checkpoints/last/pretrained_model"
(cd "$CK" && sha256sum -- *) | tee "${OUT}.ckpt_sha256.txt"
python -m lerobot_integration.offline_infer --ckpt "$CK" --dataset "$DATA_ROOT" --repo-id "$REPO_ID" \
  --device "$DEVICE" --frames "$INFER_FRAMES" --out "$OUT/offline_infer_${DEVICE}.json"
echo "=== done: losses in ${OUT}.log, inference $OUT/offline_infer_${DEVICE}.json"
