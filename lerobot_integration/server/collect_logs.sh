#!/usr/bin/env bash
# A6000, run by the USER after a run: gather the evidence of one run into one archive for the
# user's review. Masks home / work paths and token-like strings and copies no dataset, checkpoint
# weights or credentials, but the masking is a convenience, NOT a security guarantee: host names,
# internal paths, user names or other internal details can remain in logs. Only what the user has
# read and is allowed to export under the security policy leaves the server.
# Writes only ARCHIVE (must not exist).
#
#   RUN=<OUT given to train.sh> WORK=<work dir> ARCHIVE=<new .tar.gz> bash collect_logs.sh [extra files...]
set -euo pipefail

RUN=${RUN:?train.sh OUT}
WORK=${WORK:?work dir (masked as <WORK>)}
ARCHIVE=${ARCHIVE:?new .tar.gz path}
[[ -e "$ARCHIVE" ]] && { echo "$ARCHIVE exists" >&2; exit 1; }

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
D="$TMP/$(basename "$RUN")_evidence"; mkdir -p "$D"
CK="$RUN/checkpoints/last/pretrained_model"
scrub() { sed -E -e "s#${WORK%/}#<WORK>#g" -e "s#${HOME%/}#<HOME>#g" \
  -e 's#(hf_|ghp_|glpat-)[A-Za-z0-9_-]+#\1***#g' -e 's#(://)[^/@[:space:]]+@#\1***@#g'; }
shopt -s nullglob
files=("${RUN}.env.txt" "${RUN}.log" "${RUN}.ckpt_sha256.txt" "$RUN"/offline_infer_*.json
       "$CK/config.json" "$CK/train_config.json" "$@")
for f in "${files[@]}"; do
  if [[ -f "$f" ]]; then
    scrub < "$f" > "$D/$(basename "$f")"
  else
    echo "missing: $f" | scrub >> "$D/MISSING.txt"
  fi
done
find "$CK" -maxdepth 1 -type f -printf '%f %s bytes\n' 2>/dev/null | sort > "$D/checkpoint_listing.txt" || true
tar -C "$TMP" -czf "$ARCHIVE" "$(basename "$D")"
echo "wrote $ARCHIVE"
echo "Automatic masking does not make it safe to export. Open every file, remove anything internal,"
echo "and export only what the security policy allows. Contents:"
tar -tzf "$ARCHIVE"
