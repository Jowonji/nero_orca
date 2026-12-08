"""No-drive offline inference from a checkpoint on dataset frames: shape, finiteness, latency.

    python -m lerobot_integration.offline_infer --ckpt <run>/train/checkpoints/last/pretrained_model \
        --dataset <lerobot root> [--device cuda] [--frames 50] [--out report.json]

Works for any LeRobot policy checkpoint (ACT, SmolVLA, ...). No robot, no network: the frames come
from the dataset and the actions are only checked and timed. The Thor run uses this file as is.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .contract import N_JOINTS, require_usable
from .smoke_act import _to_hwc_uint8, versions


def run(ckpt: Path, root: Path, repo_id: str, device: str, frames: int) -> dict:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.utils.control_utils import predict_action

    require_usable(root)  # incomplete D1 recording: refused before the policy / dataset loaders
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg).to(device).eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=str(ckpt), preprocessor_overrides={"device_processor": {"device": device}}
    )
    ds = LeRobotDataset(repo_id, root=root)
    idx = np.linspace(0, ds.num_frames - 1, min(frames, ds.num_frames)).astype(int)
    lat, bad = [], []
    dev = torch.device(device)
    for i in idx:
        s = ds[int(i)]
        obs = {"observation.state": s["observation.state"].numpy()}
        obs.update({k: _to_hwc_uint8(s[k]) for k in ds.meta.camera_keys})
        policy.reset()  # every call computes a fresh chunk: worst-case latency
        t0 = time.perf_counter()
        a = predict_action(obs, policy, dev, pre, post, use_amp=False, task=s["task"])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        lat.append(time.perf_counter() - t0)
        a = a.numpy().reshape(-1)
        if a.shape != (N_JOINTS,) or not np.isfinite(a).all():
            bad.append(int(i))
    lat_ms = np.array(lat[1:] or lat) * 1e3  # first call includes warm-up
    return {
        "status": "pass" if not bad else "fail", "policy_type": cfg.type, "device": device,
        "frames": len(idx), "bad_frames": bad,
        "latency_ms": {"first": lat[0] * 1e3, "p50": float(np.percentile(lat_ms, 50)), "p95": float(np.percentile(lat_ms, 95))},
        "versions": versions(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rep = run(args.ckpt, args.dataset, args.repo_id or f"local/{args.dataset.name}", args.device, args.frames)
    text = json.dumps(rep, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)
    if rep["status"] != "pass":
        raise SystemExit(1)  # a failed check must fail the process (server/thor scripts use set -e)


if __name__ == "__main__":
    main()
