# Shared checks for the user-run A6000 scripts (sourced, not executed). Each check exits on failure
# before anything is written, installed or started.

die() { echo "ERROR: $*" >&2; exit 1; }

# Refuse to overwrite: every path given must not exist yet.
require_new() {
  local p
  for p in "$@"; do [[ -e "$p" || -L "$p" ]] && die "$p exists; choose a new path (nothing is overwritten)"; done
  return 0
}

# GPU allocation. GPU_IDS is the user's approved allocation; the scheduler (or the user, following the
# approval) must already have restricted visibility with CUDA_VISIBLE_DEVICES. These scripts never
# set, widen or narrow CUDA_VISIBLE_DEVICES on the GPU path: GPU_IDS must equal it exactly, and each
# entry (index or GPU-UUID, as the scheduler wrote it) must be listed by nvidia-smi. No evidence
# (unset / empty) or any difference -> stop before anything runs.
validate_gpu_allocation() {
  local ids=$1 cvd known id e='([0-9]+|GPU-[0-9a-fA-F-]+)'
  [[ -n "${CUDA_VISIBLE_DEVICES+set}" ]] || die "CUDA_VISIBLE_DEVICES is not set: no GPU allocation evidence." \
    "Run inside the scheduler allocation, or export CUDA_VISIBLE_DEVICES=<approved ids> yourself; nothing is set here"
  cvd=$CUDA_VISIBLE_DEVICES
  [[ -n "$cvd" ]] || die "CUDA_VISIBLE_DEVICES is empty: no GPU is allocated to this shell"
  [[ "$ids" =~ ^$e(,$e)*$ ]] || die "GPU_IDS '$ids' must look like 3, 3,4 or GPU-<uuid> (no spaces, no ranges)"
  [[ $(tr ',' '\n' <<<"$ids" | sort | uniq -d | wc -l) -eq 0 ]] || die "GPU_IDS '$ids' repeats an id"
  [[ "$ids" == "$cvd" ]] || die "GPU_IDS '$ids' != existing CUDA_VISIBLE_DEVICES '$cvd'" \
    "(outside the scheduler / approved allocation); CUDA_VISIBLE_DEVICES is left as it is"
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found; cannot check GPU_IDS"
  known=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader) || die "nvidia-smi failed; cannot check GPU_IDS"
  known=$(tr -d ' ' <<<"$known" | tr ',' '\n')
  for id in ${ids//,/ }; do
    grep -qx -- "$id" <<<"$known" || die "GPU $id is not listed by nvidia-smi on this host"
  done
}

# Operating scope of the initial ACT / SmolVLA smokes: exactly one GPU. Multi-GPU (accelerate) is a
# follow-up research item and is refused here, not attempted.
require_single_gpu() {
  [[ "$1" != *,* ]] || die "GPU_IDS '$1' has more than one GPU: the initial smokes support a single GPU only" \
    "(multi-GPU / accelerate is a follow-up item). Allocate one GPU and run again"
}

# SMOLVLA_PATH: an absolute local directory with a policy checkpoint, never a Hub id. Its VLM
# (config vlm_model_name) must be a local directory or already in HF_HOME's hub cache.
validate_smolvla_path() {
  local p=$1 vlm cache
  [[ "$p" == /* ]] || die "SMOLVLA_PATH '$p' must be an absolute local path (a Hub id would download)"
  [[ -d "$p" ]] || die "SMOLVLA_PATH '$p' is not a directory"
  for f in config.json model.safetensors; do [[ -f "$p/$f" ]] || die "SMOLVLA_PATH has no $f"; done
  [[ -n "${HF_HOME:-}" && -d "$HF_HOME" ]] || die "HF_HOME must be set to the approved, existing HF cache directory"
  vlm=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('vlm_model_name') or '')" "$p/config.json") \
    || die "cannot read $p/config.json"
  [[ -n "$vlm" ]] || die "$p/config.json has no vlm_model_name"
  if [[ "$vlm" == /* ]]; then
    [[ -d "$vlm" ]] || die "vlm_model_name '$vlm' is not a directory"
  else
    cache="${HF_HUB_CACHE:-$HF_HOME/hub}/models--${vlm//\//--}"
    [[ -d "$cache" ]] || die "VLM '$vlm' not in the approved cache ($cache); no download is attempted"
  fi
}
