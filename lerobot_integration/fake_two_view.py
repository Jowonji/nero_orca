"""Synthetic dataset in the new contract (global_rgb + local_rgb + 24-D state/action).

    python -m lerobot_integration.fake_two_view [--out datasets/d1_l1_offline_01/lerobot/fake_two_view]

The October data has one real view, so the two-view keys, shapes and the training/inference path
for them are checked on synthetic frames. Values are smooth curves inside the ORCA ROM and a
plausible NERO range; images carry a square whose position follows the state so the views are
not constant. Not robot data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from .contract import CAMERAS, N_JOINTS, dataset_features

WORK = Path(__file__).resolve().parent.parent / "datasets" / "d1_l1_offline_01"
DEFAULT_OUT = WORK / "lerobot" / "fake_two_view"
FPS = 15


def _frame(shape, phase: float, tint: int) -> np.ndarray:
    h, w, _ = shape
    img = np.zeros(shape, dtype=np.uint8)
    img[..., 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    img[..., 2] = tint
    cy, cx = int(h / 2 + 0.3 * h * np.sin(phase)), int(w / 2 + 0.3 * w * np.cos(phase))
    img[max(cy - 20, 0) : cy + 20, max(cx - 20, 0) : cx + 20, 1] = 255
    return img


def build(out: Path, episodes: int = 2, frames: int = 40) -> LeRobotDataset:
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new --out")
    ds = LeRobotDataset.create(
        repo_id="local/fake_two_view", fps=FPS, features=dataset_features(), root=out,
        robot_type="nero_orca", use_videos=True,
    )
    base = np.linspace(-20.0, 20.0, N_JOINTS)
    for ep in range(episodes):
        t = np.arange(frames + 1) / FPS
        traj = base[None, :] + 15.0 * np.sin(2 * np.pi * 0.3 * t[:, None] + ep + np.arange(N_JOINTS)[None, :] * 0.2)
        for i in range(frames):
            phase = 2 * np.pi * 0.3 * t[i] + ep
            frame = {
                "observation.state": traj[i].astype(np.float32),
                "action": traj[i + 1].astype(np.float32),
                "task": "synthetic two-view contract check",
            }
            for k, cam in enumerate(CAMERAS):
                frame[cam.dataset_key] = _frame(cam.shape, phase, 60 * (k + 1))
            ds.add_frame(frame)
        ds.save_episode()
    ds.finalize()
    print(f"{out}: episodes={ds.num_episodes} frames={ds.num_frames} features={list(ds.meta.features)}")
    return ds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--frames", type=int, default=40)
    args = ap.parse_args()
    build(args.out, args.episodes, args.frames)


if __name__ == "__main__":
    main()
