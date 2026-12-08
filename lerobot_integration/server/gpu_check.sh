#!/usr/bin/env bash
# A6000, run by the USER after setup_env.sh: CUDA check on the allocated GPUs only.
# CUDA_VISIBLE_DEVICES must already be set by the scheduler (or by the user per the approval) and is
# never changed here; GPU_IDS must equal it and be listed by nvidia-smi (common.sh). torch must then
# see exactly that many devices. Allocates one 1024x1024 matmul per device, nothing else.
#
# Single GPU only (initial smoke scope; multi-GPU is a follow-up item).
#
#   ENV_DIR=<work>/venv-d1 GPU_IDS=<the one approved id = $CUDA_VISIBLE_DEVICES> OUT=<new file> bash gpu_check.sh
set -euo pipefail

ENV_DIR=${ENV_DIR:?env made by setup_env.sh}
GPU_IDS=${GPU_IDS:?the one allocated GPU id, e.g. 3}
OUT=${OUT:?new output file}
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
require_new "$OUT"
[[ -x "$ENV_DIR/bin/python" ]] || die "$ENV_DIR/bin/python not found"
validate_gpu_allocation "$GPU_IDS"   # CUDA_VISIBLE_DEVICES is inherited unchanged
require_single_gpu "$GPU_IDS"

{
  echo "=== $(date '+%F %T') gpu_check CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv -i "$GPU_IDS"
  "$ENV_DIR/bin/python" - "$GPU_IDS" <<'PY'
import sys, torch
want = len(sys.argv[1].split(","))
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit("FAIL: torch.cuda.is_available() is False")
n = torch.cuda.device_count()
if n != want:
    sys.exit(f"FAIL: torch sees {n} device(s), GPU_IDS has {want}")
for i in range(n):
    x = torch.randn(1024, 1024, device=f"cuda:{i}")
    v = float((x @ x).abs().mean())
    print(f"cuda:{i} {torch.cuda.get_device_name(i)} matmul ok ({v:.3f}),"
          f" {torch.cuda.mem_get_info(i)[0] / 2**30:.1f} GiB free")
print("PASS")
PY
} 2>&1 | tee "$OUT"
