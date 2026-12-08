#!/usr/bin/env bash
# DEV PC, run by the USER after review: package the reviewed code SHA and the approved smoke
# datasets for the approved transfer method. Writes only into BUNDLE (must not exist); sends nothing.
#
#   SHA=<reviewed commit> BUNDLE=<new dir> PY=<python with numpy> \
#     bash lerobot_integration/server/make_bundle.sh <lerobot root> [<lerobot root> ...]
#
# Dataset folder names must match [A-Za-z0-9][A-Za-z0-9._-]* (they become data_<name>.tar);
# anything else (spaces etc.) is refused before anything is built.
# BUNDLE and the dataset roots may be relative to the current directory; they are resolved to
# absolute paths before the script changes directory. PY: a command name on PATH, or a path with no
# ".." component (absolute, or relative without ".."); it is only prefixed with $PWD, never
# resolved, so a venv python symlink stays the venv python. Control characters in any path, before
# or after resolution, are refused; other ambiguous input is refused, not interpreted.
#
# Output: code.tar (git archive of lerobot_integration/ at SHA + CODE_SHA = full SHA),
# data_<name>.tar per dataset, manifest.json (deploy_check make: full SHA, every code file hash,
# dataset file hashes and contract class), SHA256SUMS, env_check.sh + env_check.sh.sha256 (for the
# first server step, before the bundle is unpacked). Server side: A6000_RUNBOOK.md.
set -euo pipefail

SHA=${SHA:?reviewed commit SHA}
BUNDLE=${BUNDLE:?new output directory}
PY=${PY:-python3}
[[ $# -ge 1 ]] || { echo "give at least one dataset root" >&2; exit 1; }
# Raw input paths are checked before any normalization: a control character (newline, tab, ...)
# is refused. $(...) drops trailing newlines, so "sample<newline>" would otherwise become "sample".
for p in "$BUNDLE" "$PY" "$@"; do
  [[ "$p" != *[[:cntrl:]]* ]] || { printf 'path %q has a control character; not supported\n' "$p" >&2; exit 1; }
done
[[ -e "$BUNDLE" ]] && { echo "$BUNDLE exists (nothing is overwritten)" >&2; exit 1; }

# resolve relative to the caller's directory, before any cd, without altering the result:
# realpath's output keeps its bytes (sentinel x, then exactly one newline removed)
abspath() { local out; out=$(realpath "$@"; printf x) || return 1; out=${out%x}; printf '%s' "${out%$'\n'}"; }
BUNDLE=$(abspath -m -- "$BUNDLE" && printf x) || { echo "cannot resolve BUNDLE" >&2; exit 1; }; BUNDLE=${BUNDLE%x}
# PY is not normalized: lexical "a/link/.." differs from what the kernel opens, so ".." is refused
# up front, and the venv symlink is kept as given (realpath would swap in the system python).
if [[ "$PY" == */* ]]; then
  [[ "/$PY/" != */../* ]] || { printf 'PY %q has a ".." component; give it without ".." (e.g. an absolute path)\n' "$PY" >&2; exit 1; }
  [[ "$PY" == /* ]] || PY="$PWD/$PY"
else PY=$(command -v -- "$PY" && printf x) || { echo "PY not found" >&2; exit 1; }; PY=${PY%x}; PY=${PY%$'\n'}; fi
for p in "$BUNDLE" "$PY"; do  # after resolution too ($PWD, a symlinked parent, PATH may add them)
  [[ "$p" != *[[:cntrl:]]* ]] || { printf 'resolved path %q has a control character; not supported\n' "$p" >&2; exit 1; }
done
[[ "$PY" == /* && -f "$PY" && -x "$PY" ]] || { printf 'PY %q is not an executable file\n' "$PY" >&2; exit 1; }
[[ -e "$BUNDLE" ]] && { echo "$BUNDLE exists (nothing is overwritten)" >&2; exit 1; }
roots=()
# Archive name rule (also enforced by the RUNBOOK deploy block): data_<name>.tar with <name> =
# [A-Za-z0-9][A-Za-z0-9._-]* - no spaces, quotes, backslashes, newlines, leading dot or dash.
NAME_RE='^[A-Za-z0-9][A-Za-z0-9._-]*$'
for d in "$@"; do
  [[ -f "$d/meta/info.json" ]] || { echo "$d is not a LeRobot dataset root" >&2; exit 1; }
  r=$(abspath -e -- "$d" && printf x) || { echo "cannot resolve dataset path" >&2; exit 1; }; r=${r%x}
  [[ "$r" != *[[:cntrl:]]* && -d "$r" && "$r" -ef "$d" ]] || { printf 'dataset %q did not resolve to itself\n' "$d" >&2; exit 1; }
  n=${r##*/}   # name rule checked on the normalized path too
  [[ "$n" =~ $NAME_RE ]] || { echo "dataset folder name '$n' not allowed in a bundle (rule $NAME_RE); rename a copy" >&2; exit 1; }
  roots+=("$r")
done
names=$(for d in "${roots[@]}"; do basename "$d"; done | sort | uniq -d)
[[ -z "$names" ]] || { echo "dataset names repeat: $names" >&2; exit 1; }

REPO=$(git rev-parse --show-toplevel)
FULL=$(git -C "$REPO" rev-parse --verify "$SHA^{commit}")

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
OUTD="$TMP/bundle"  # built here, moved to BUNDLE only when complete
mkdir -p "$TMP/code" "$OUTD"
git -C "$REPO" archive --format=tar "$FULL" lerobot_integration | tar -x -C "$TMP/code"
echo "$FULL" > "$TMP/code/CODE_SHA"
# manifest from the code at SHA (not the working tree), before tar so no __pycache__ is packed
ds_args=(); for d in "${roots[@]}"; do ds_args+=(--dataset "$d"); done
(cd "$TMP/code" && "$PY" -B -m lerobot_integration.deploy_check make --code-sha "$FULL" --code-root "$TMP/code" \
  "${ds_args[@]}" --out "$OUTD/manifest.json" >/dev/null)
tar -C "$TMP" -cf "$OUTD/code.tar" code
for d in "${roots[@]}"; do
  tar -C "$(dirname "$d")" -cf "$OUTD/data_$(basename "$d").tar" "$(basename "$d")"
done
cp "$TMP/code/lerobot_integration/server/env_check.sh" "$OUTD/env_check.sh"
(cd "$OUTD" && sha256sum env_check.sh > env_check.sh.sha256 \
  && sha256sum code.tar data_*.tar manifest.json > SHA256SUMS)
mv -n -- "$OUTD" "$BUNDLE"
[[ -e "$OUTD" ]] && { echo "could not move bundle to $BUNDLE" >&2; exit 1; }
ls -la "$BUNDLE"; cat "$BUNDLE/SHA256SUMS" "$BUNDLE/env_check.sh.sha256"
