#!/usr/bin/env bash
# A6000 read-only environment check. The USER runs this on the server; nothing is installed,
# downloaded, written outside OUT or sent anywhere. Review the output before sharing it.
#
#   WORK_DIR=<approved work dir> [MODEL_DIR=<approved local smolvla_base dir>] [OUT=<file>] bash env_check.sh
#
# Secrets: URLs are printed with credentials masked, environment values only for an allow-list;
# no user names, host names, GPU UUIDs or process ids are printed.
set -uo pipefail   # no -e: a missing tool is reported, not fatal

WORK_DIR=${WORK_DIR:?approved work directory}
MODEL_DIR=${MODEL_DIR:-}
OUT=${OUT:-}

mask() { sed -E 's#(://)[^/@[:space:]]+@#\1***@#g; s#(hf_|ghp_|glpat-)[A-Za-z0-9_-]+#\1***#g; s#(token|password|passwd|secret)([=: ]+)[^[:space:]]+#\1\2***#Ig'; }
sec() { printf '\n=== %s\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }

report() {
  sec "time"; date '+%F %T %z'
  sec "os"; uname -srm; grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release 2>/dev/null
  sec "cpu / memory"; echo "nproc $(nproc 2>/dev/null)"; free -g 2>/dev/null | head -2; echo "ulimit -n $(ulimit -n)"
  sec "python"
  for p in python3 python3.10 python3.11 python3.12 python3.13; do
    have "$p" && echo "$p: $($p --version 2>&1) at $(command -v "$p")"
  done
  have python3 && python3 -c "import venv, ensurepip; print('venv + ensurepip: ok')" 2>&1 | tail -1
  for t in conda mamba uv pip3 git git-lfs ffmpeg; do
    have "$t" && echo "$t: $($t --version 2>&1 | head -1)" || echo "$t: not found"
  done
  sec "nvidia"
  if have nvidia-smi && nvidia-smi --query-gpu=index,name,memory.total,memory.free,memory.used,utilization.gpu,driver_version --format=csv; then
    nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | head -1
    echo "compute processes per GPU (count, MiB):"
    nvidia-smi --query-compute-apps=gpu_bus_id,used_memory --format=csv,noheader 2>/dev/null \
      | awk -F', ' '{n[$1]++; m[$1]+=$2} END {for (k in n) print "  " k, n[k], m[k]}'
    nvidia-smi topo -m 2>/dev/null | head -12
  else
    echo "nvidia-smi: not found or failed (output above)"
  fi
  have nvcc && nvcc --version | tail -2 || echo "nvcc: not found (fine: pip CUDA wheels bring their runtime)"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>}"
  sec "scheduler (presence only)"
  for t in sbatch squeue sinfo qsub kubectl docker apptainer singularity; do have "$t" && echo "$t: present"; done
  have sinfo && sinfo -s 2>/dev/null | head -10
  sec "work dir"
  if [[ -d "$WORK_DIR" ]]; then
    df -h "$WORK_DIR" | tail -1; df -i "$WORK_DIR" | tail -1
    [[ -w "$WORK_DIR" ]] && echo "writable: yes" || echo "writable: NO"
    echo "mode $(stat -c %a "$WORK_DIR"), fs $(stat -f -c %T "$WORK_DIR")"
  else
    echo "$WORK_DIR: does not exist"
  fi
  df -h /tmp 2>/dev/null | tail -1
  sec "package sources (masked)"
  have pip3 && pip3 config list 2>/dev/null | mask
  for f in /etc/pip.conf "$HOME/.pip/pip.conf" "$HOME/.config/pip/pip.conf" "$HOME/.condarc"; do
    [[ -f "$f" ]] && { echo "-- $f"; grep -Ev '^\s*(#|$)' "$f" | mask; }
  done
  for v in PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS HF_ENDPOINT HTTP_PROXY HTTPS_PROXY NO_PROXY; do
    [[ -n "${!v-}" ]] && echo "$v=$(printf '%s' "${!v}" | mask)"
  done
  for v in HF_HOME HF_HUB_CACHE HF_HUB_OFFLINE TRANSFORMERS_OFFLINE TORCH_HOME XDG_CACHE_HOME; do
    echo "$v=${!v-<unset>}"
  done
  [[ -n "${HF_TOKEN-}" ]] && echo "HF_TOKEN: set (value not shown)"
  sec "model dir"
  if [[ -n "$MODEL_DIR" ]]; then
    ls -la "$MODEL_DIR" 2>&1 | head -30
    if [[ -f "$MODEL_DIR/config.json" ]] && have python3; then
      python3 - "$MODEL_DIR/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
print("type:", c.get("type"), "| vlm_model_name:", c.get("vlm_model_name"))
for k in ("input_features", "output_features"):
    print(k + ":", {n: v.get("shape") for n, v in (c.get(k) or {}).items()})
for k in ("max_state_dim", "max_action_dim", "chunk_size", "n_action_steps", "empty_cameras", "resize_imgs_with_padding"):
    print(k + ":", c.get(k))
PY
    fi
  else
    echo "MODEL_DIR not given"
  fi
}

if [[ -n "$OUT" ]]; then
  [[ -e "$OUT" ]] && { echo "$OUT exists" >&2; exit 1; }
  report 2>&1 | tee "$OUT"
else
  report 2>&1
fi
