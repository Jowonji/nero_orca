"""Read-only audit of the October 2026 LeRobot datasets (channels, provenance, timing, boundaries).

    python -m lerobot_integration.october_audit [--source ~/workspace/nero_orca/datasets] \
        [--out datasets/d1_l1_offline_01/audit/october_audit.json]

Facts it relies on (orca_teleop scripts/record_dataset.py + combined_sink.py at recording time):

- ``observation.images.frontal`` is ``CombinedNeroOrcaSink._render()``: a MuJoCo render. Not a
  real camera; excluded from any real-robot policy input.
- ``observation.images.data`` is the OpenCV "data" camera (Orbbec Gemini 335, serial in
  record_pick.sh), fixed behind/above the robot. The only real RGB view.
- ``observation.state``: hardware feedback when the device mode was shadow/real, else MuJoCo qpos.
  A missing ORCA reading silently fell back to the MuJoCo mirror.
- ``action``: NERO = the IK command before ``NeroOutput.send`` filtering, ORCA = retargeter command
  with the sink's wrist; i.e. the *request*, not the delivered command of the new contract.
- ``timestamp`` = frame_index / fps written by LeRobot; there is no wall-clock stamp per frame.
- Hand values before 2026-10-14 16:38 are mirrored (teleop-workcell-and-data-plan §6.4).

The device modes come from the per-dataset log (``datasets/<name>.log``) when it exists.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .contract import JOINT_NAMES, ORCA_JOINTS

DEFAULT_SOURCE = Path.home() / "workspace" / "nero_orca" / "datasets"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "datasets" / "d1_l1_offline_01" / "audit" / "october_audit.json"
HAND_SIGN_FIX = dt.datetime(2026, 10, 14, 16, 38)
VIEW_KIND = {"observation.images.frontal": "mujoco_render", "observation.images.data": "real_rgb_orbbec_data_camera"}
FROZEN_TAIL_FRAMES = 15  # 1 s at 15 fps with identical arm state
HAND_CONFIG = Path(__file__).resolve().parent.parent / "config" / "orcahand_right" / "config.yaml"
ROM_MARGIN_DEG = 5.0


def _orca_roms() -> dict[str, list[float]]:
    from orca_core import OrcaHandConfig

    return dict(OrcaHandConfig.from_config_path(config_path=str(HAND_CONFIG)).joint_roms_dict)


def _log_facts(log: Path) -> dict:
    if not log.exists():
        return {"log": None}
    text = log.read_text(errors="replace")
    runs = re.findall(r"^=== (\S+ \S+) ", text, flags=re.M)
    modes = re.findall(r"Combined sink connected: .* nero=(\w+) orca=(\w+)", text)
    return {
        "log": str(log),
        "runs": runs,
        "modes_per_run": [{"nero": n, "orca": o} for n, o in modes],
        "captured_frames_per_run": [int(x) for x in re.findall(r"captured (\d+) frames", text)],
        "episodes_saved": text.count("Episode saved."),
        "command_held_lines": len(re.findall(r"command held", text)),
        "observation_failures": text.count("Observation capture failed"),
    }


def audit_dataset(root: Path) -> dict:
    info = json.loads((root / "meta" / "info.json").read_text())
    rep: dict = {
        "name": root.name,
        "codebase_version": info.get("codebase_version"),
        "fps": info["fps"],
        "total_episodes": info["total_episodes"],
        "total_frames": info["total_frames"],
        "views": {
            k: {"kind": VIEW_KIND.get(k, "unknown"), "shape": v["shape"], "codec": v.get("info", {}).get("video.codec")}
            for k, v in info["features"].items()
            if v.get("dtype") == "video"
        },
        "state_names_match_contract": info["features"]["observation.state"].get("names") == list(JOINT_NAMES),
        "action_names_match_contract": info["features"]["action"].get("names") == list(JOINT_NAMES),
    }
    rep["real_rgb_view_count"] = sum(1 for v in rep["views"].values() if v["kind"].startswith("real"))
    rep.update(_log_facts(root.parent / f"{root.name}.log"))

    parquet = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not parquet:
        rep["usable"] = False
        rep["exclusion"] = ["no data parquet"]
        return rep
    written = dt.datetime.fromtimestamp(min(p.stat().st_mtime for p in parquet))
    rep["data_written"] = written.isoformat(timespec="seconds")
    df = pd.concat([pd.read_parquet(p) for p in parquet], ignore_index=True)
    eps = pd.read_parquet(sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))[0])
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    rep["tasks"] = [str(t) for t in tasks.index]
    state = np.stack(df["observation.state"].to_numpy())
    action = np.stack(df["action"].to_numpy())
    rep["nan_state"] = int(np.isnan(state).sum())
    rep["nan_action"] = int(np.isnan(action).sum())

    ep_rows = []
    for _, e in eps.iterrows():
        lo, hi = int(e["dataset_from_index"]), int(e["dataset_to_index"])
        sub = df.iloc[lo:hi]
        ts = sub["timestamp"].to_numpy(dtype=np.float64)
        fi = sub["frame_index"].to_numpy()
        st, ac = state[lo:hi], action[lo:hi]
        arm_err = np.abs(st[:, :7] - ac[:, :7])
        tail = st[-FROZEN_TAIL_FRAMES:, :7]
        moved = np.abs(np.diff(st[:, :7], axis=0)).max(axis=1) > 1e-6
        last_move = int(np.nonzero(moved)[0][-1] + 1) if moved.any() else 0
        ep_rows.append({
            "episode_index": int(e["episode_index"]),
            "length": hi - lo,
            "duration_s": float(ts[-1] - ts[0]) if len(ts) else 0.0,
            "frame_index_contiguous": bool(np.array_equal(fi, np.arange(len(fi)))),
            "timestamp_equals_frame_over_fps": bool(np.allclose(ts, fi / info["fps"], atol=1e-4)),
            "episode_ids_consistent": bool((sub["episode_index"] == e["episode_index"]).all()),
            "arm_state_minus_action_deg": {"mean": float(arm_err.mean()), "p95": float(np.percentile(arm_err, 95)), "max": float(arm_err.max())},
            "arm_state_frozen_tail": bool(len(tail) == FROZEN_TAIL_FRAMES and np.ptp(tail, axis=0).max() < 1e-6),
            "arm_last_state_change_frame": last_move,
            "hand_state_range_deg": [float(st[:, 7:].min()), float(st[:, 7:].max())],
            "hand_action_range_deg": [float(ac[:, 7:].min()), float(ac[:, 7:].max())],
        })
    rep["episodes"] = ep_rows

    roms = _orca_roms()
    out_of_rom = {}
    for i, jid in enumerate(ORCA_JOINTS, start=7):
        lo, hi = roms[jid]
        bad = (state[:, i] < lo - ROM_MARGIN_DEG) | (state[:, i] > hi + ROM_MARGIN_DEG)
        if bad.any():
            out_of_rom[jid] = {"frames": int(bad.sum()), "min": float(state[:, i].min()), "max": float(state[:, i].max()), "rom": [lo, hi]}
    rep["hand_state_out_of_rom"] = out_of_rom
    rep["warnings"] = (
        [f"hand state outside ORCA ROM +-{ROM_MARGIN_DEG:g} deg: {sorted(out_of_rom)} (readback wrap, see DEVELOPMENT_LOG H1)"]
        if out_of_rom else []
    )

    exclusion = []
    modes = rep.get("modes_per_run") or []
    if not modes:
        exclusion.append("device modes unknown (no log): state may be MuJoCo, not hardware")
    elif any(m["nero"] != "real" or m["orca"] != "real" for m in modes[-1:]):
        exclusion.append(f"last run modes {modes[-1]}: not hardware-in-the-loop for both devices")
    if written < HAND_SIGN_FIX:
        exclusion.append("written before 2026-10-14 16:38 hand-sign fix: hand values mirrored")
    if rep["real_rgb_view_count"] == 0:
        exclusion.append("no real RGB view")
    if any(e["arm_state_frozen_tail"] for e in ep_rows):
        exclusion.append("arm state frozen at episode end (possible CAN drop)")
    rep["exclusion"] = exclusion
    rep["usable"] = not exclusion
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    roots = sorted(p.parent.parent for p in args.source.glob("*/meta/info.json"))
    report = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "source": str(args.source),
        "contract_joint_names": list(JOINT_NAMES),
        "datasets": [audit_dataset(r) for r in roots],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for d in report["datasets"]:
        eps = d.get("episodes", [])
        err = eps[0]["arm_state_minus_action_deg"]["mean"] if eps else float("nan")
        print(f"{d['name']:26s} frames={d['total_frames']:5d} real_rgb={d['real_rgb_view_count']} "
              f"written={d.get('data_written', '-'):19s} arm|s-a|={err:6.2f} usable={d['usable']} {d['exclusion']} {d.get('warnings', [])}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
