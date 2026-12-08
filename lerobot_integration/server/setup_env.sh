#!/usr/bin/env bash
# Isolated user-owned training env on the A6000. The USER runs this, after env_check.sh results
# have fixed the Python / CUDA / PyTorch combination and the approved package source.
# No sudo, no system package, no shell rc change; everything goes into ENV_DIR (must not exist).
# Without APPLY=1 it only prints what it would run.
#
#   PYTHON=/usr/bin/python3.12 ENV_DIR=<work>/venv-d1 \
#   TORCH_SPEC="torch==<ver> torchvision==<ver>" TORCH_INDEX_URL=<approved CUDA wheel index> \
#   PIP_INDEX_URL=<approved mirror> [APPLY=1] bash setup_env.sh
#
#   offline wheelhouse instead of indexes:  WHEELHOUSE=<dir of approved wheels> (no network)
#
# All of PYTHON, TORCH_SPEC and one source (WHEELHOUSE, or PIP_INDEX_URL [+ TORCH_INDEX_URL]) are
# required on purpose: the combination is not decided until the env check is back.
#
# Package source scope: only the given WHEELHOUSE / index URLs. User and global pip config files are
# ignored (PIP_CONFIG_FILE=/dev/null) so no other index or extra-index can come in.
# Cache scope: pip cache only in PIP_CACHE_DIR (default ${ENV_DIR}.pipcache, beside the env).
# This script does not touch a GPU (CUDA_VISIBLE_DEVICES=""); verify CUDA afterwards with
# gpu_check.sh on the explicitly allocated GPU_IDS.
set -euo pipefail

PYTHON=${PYTHON:?explicit interpreter, e.g. /usr/bin/python3.12 (from env_check)}
ENV_DIR=${ENV_DIR:?new env directory under the approved work dir}
TORCH_SPEC=${TORCH_SPEC:?e.g. "torch==2.x.y torchvision==0.x.y" matching the driver (from env_check)}
LEROBOT_SPEC=${LEROBOT_SPEC:-lerobot[smolvla]==0.4.4}
WHEELHOUSE=${WHEELHOUSE:-}
PIP_INDEX_URL=${PIP_INDEX_URL:-}
TORCH_INDEX_URL=${TORCH_INDEX_URL:-}
APPLY=${APPLY:-0}
PIP_CACHE_DIR=${PIP_CACHE_DIR:-${ENV_DIR%/}.pipcache}
export PIP_CONFIG_FILE=/dev/null PIP_CACHE_DIR CUDA_VISIBLE_DEVICES=""
unset PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_TRUSTED_HOST

[[ $(id -u) -eq 0 ]] && { echo "refusing to run as root" >&2; exit 1; }
for p in "$ENV_DIR" "${ENV_DIR%/}.install.log" "${ENV_DIR%/}.freeze.txt"; do
  [[ -e "$p" ]] && { echo "$p exists; choose a new ENV_DIR (nothing is overwritten)" >&2; exit 1; }
done
if [[ -n "$WHEELHOUSE" ]]; then
  src=(--no-index --find-links "$WHEELHOUSE"); torch_src=("${src[@]}")
elif [[ -n "$PIP_INDEX_URL" ]]; then
  src=(--index-url "$PIP_INDEX_URL")
  if [[ -n "$TORCH_INDEX_URL" ]]; then  # CUDA wheels from their index, their deps from the mirror
    torch_src=(--index-url "$TORCH_INDEX_URL" --extra-index-url "$PIP_INDEX_URL")
  else
    torch_src=("${src[@]}")
  fi
else
  echo "set WHEELHOUSE or PIP_INDEX_URL (the approved source); no default index is used" >&2; exit 1
fi
mask() { sed -E 's#(://)[^/@[:space:]]+@#\1***@#g'; }

LOG="${ENV_DIR%/}.install.log"
PY_ENV="$ENV_DIR/bin/python"
PIP=("$PY_ENV" -m pip --no-input --disable-pip-version-check)
read -r -a torch_pkgs <<<"$TORCH_SPEC"
run() { printf "+"; printf " %q" "$@" | mask; echo; if [[ "$APPLY" == 1 ]]; then "$@"; fi; }
steps() {
  run "$PYTHON" -m venv "$ENV_DIR"
  run "${PIP[@]}" install "${torch_src[@]}" "${torch_pkgs[@]}"
  run "${PIP[@]}" install "${src[@]}" "$LEROBOT_SPEC"
  run "${PIP[@]}" check
}

echo "=== $(date '+%F %T') setup_env APPLY=$APPLY"
echo "pip config files ignored; cache: $PIP_CACHE_DIR"
if [[ "$APPLY" != 1 ]]; then
  steps
  echo "dry run: nothing installed. Re-run with APPLY=1 after reviewing the commands above."
  exit 0
fi

{
  echo "=== $(date '+%F %T') $(uname -srm) $($PYTHON --version 2>&1)"
  steps
  "$PY_ENV" -m pip freeze > "${ENV_DIR%/}.freeze.txt"
  "$PY_ENV" - <<'PY'
import importlib.metadata as md, torch, lerobot  # imports only; no GPU is touched here
for p in ("lerobot", "torch", "torchvision", "torchcodec", "av", "transformers", "accelerate", "numpy"):
    try:
        print(p, md.version(p))
    except md.PackageNotFoundError:
        print(p, "NOT INSTALLED")
print("torch built for CUDA", torch.version.cuda, "(GPU check: gpu_check.sh)")
PY
} 2>&1 | tee "$LOG"
echo "log: $LOG  freeze: ${ENV_DIR%/}.freeze.txt"
