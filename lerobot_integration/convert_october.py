"""Build the October smoke dataset: hardware-in-the-loop episodes, MuJoCo render removed.

    python -m lerobot_integration.convert_october \
        [--audit datasets/d1_l1_offline_01/audit/october_audit.json] \
        [--out datasets/d1_l1_offline_01/lerobot/october_real_smoke]

Only datasets the audit marks ``usable`` are taken (nero=real and orca=real in the log, written
after the hand-sign fix, a real RGB view). The sources are only read. ``observation.images.frontal``
(MuJoCo render) is dropped; ``observation.images.data`` (the single real Orbbec data camera) is
kept under its own name: it is neither the new Global (ZED2i) nor Local (Gemini) view, so the new
two-view contract is checked separately with synthetic input (``fake_two_view.py``).

The October ``action`` is the pre-filter request (IK command), not the delivered command of the
new contract; this dataset is for pipeline smoke tests only, never for a performance claim.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from lerobot.datasets.dataset_tools import merge_datasets, modify_features
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from .october_audit import DEFAULT_OUT as DEFAULT_AUDIT

WORK = Path(__file__).resolve().parent.parent / "datasets" / "d1_l1_offline_01"
DEFAULT_DATASET = WORK / "lerobot" / "october_real_smoke"
RENDER_KEY = "observation.images.frontal"
REPO_ID = "local/october_real_smoke"


def convert(audit_path: Path, out: Path) -> Path:
    audit = json.loads(audit_path.read_text())
    src_root = Path(audit["source"])
    picked = [d for d in audit["datasets"] if d["usable"]]
    if not picked:
        raise SystemExit("audit lists no usable dataset")
    tmp = out.parent / f"{out.name}.parts"
    if out.exists() or tmp.exists():
        raise SystemExit(f"{out} (or {tmp}) exists; choose a new --out")
    parts = []
    for d in picked:
        src = LeRobotDataset(f"local/{d['name']}", root=src_root / d["name"])
        parts.append(
            modify_features(src, remove_features=[RENDER_KEY], output_dir=tmp / d["name"], repo_id=f"local/{d['name']}_norender")
        )
    merged = merge_datasets(parts, output_repo_id=REPO_ID, output_dir=out)
    shutil.rmtree(tmp)
    provenance = {
        "repo_id": REPO_ID,
        "sources": [
            {"name": d["name"], "root": str(src_root / d["name"]), "frames": d["total_frames"],
             "modes": d.get("modes_per_run", [])[-1:], "data_written": d.get("data_written"),
             "warnings": d.get("warnings", [])}
            for d in picked
        ],
        "dropped": [RENDER_KEY + " (MuJoCo render)"],
        "real_rgb_views": ["observation.images.data (Orbbec Gemini 335 data camera, fixed; not ZED2i global / Gemini local)"],
        "state": "hardware feedback (deg), contract order",
        "action": "pre-filter request: NERO IK command + ORCA retarget command (deg); not the delivered command",
        "timestamp": "frame_index / fps; no per-frame wall clock",
        "use": "pipeline smoke only; no performance judgement",
    }
    (out / "meta" / "d1_l1_provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    print(f"{out}: episodes={merged.num_episodes} frames={merged.num_frames} features={list(merged.meta.features)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    ap.add_argument("--out", type=Path, default=DEFAULT_DATASET)
    args = ap.parse_args()
    convert(args.audit, args.out)


if __name__ == "__main__":
    main()
