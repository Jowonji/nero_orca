"""ACT smoke: dataset load/replay → lerobot-train → checkpoint → reload → offline inference.

    python -m lerobot_integration.smoke_act --dataset datasets/d1_l1_offline_01/lerobot/october_real_smoke \
        --run datasets/d1_l1_offline_01/runs/act_october [--steps 5]

Pipeline check only (tiny ACT, random backbone, CPU, a few steps); no performance judgement.
Training goes through the stock ``lerobot-train`` entry point, so the server run differs only in
its arguments (README). Stages and evidence go to ``<run>/smoke_report.json``.

For a dataset with the contract views (global_rgb + local_rgb) the last stage runs the policy in
a closed loop against ``NeroOrcaRobot`` with fake devices behind the real ``NeroOutput`` /
``OrcaOutput`` in shadow mode and ``dispatch=no_send``: observation → policy → send_action, and
checks that nothing reached a device.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .contract import CAMERAS, JOINT_NAMES, N_JOINTS, require_usable

VENV_BIN = Path(sys.executable).parent
TINY_ACT = [
    "--policy.pretrained_backbone_weights=null",  # no ImageNet download on this PC
    "--policy.chunk_size=10",
    "--policy.n_action_steps=10",
    "--policy.dim_model=64",
    "--policy.n_heads=2",
    "--policy.dim_feedforward=128",
    "--policy.n_encoder_layers=1",
    "--policy.n_decoder_layers=1",
]


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "executable": sys.executable}
    for pkg in ("lerobot", "torch", "torchvision", "torchcodec", "av", "transformers", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    try:
        out["cuda_available"] = torch.cuda.is_available()
    except Exception as exc:  # driver mismatch on the dev PC
        out["cuda_available"] = f"error: {exc}"
    return out


def _to_hwc_uint8(img: torch.Tensor) -> np.ndarray:
    return (img.permute(1, 2, 0).clamp(0, 1) * 255).round().to(torch.uint8).numpy()


def stage_dataset(root: Path, repo_id: str) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root)
    rep: dict = {
        "root": str(root),
        "episodes": ds.num_episodes,
        "frames": ds.num_frames,
        "fps": ds.fps,
        "features": {k: {"dtype": v["dtype"], "shape": list(v["shape"])} for k, v in ds.meta.features.items()},
        "camera_keys": ds.meta.camera_keys,
        "state_names_match_contract": ds.meta.features["observation.state"].get("names") == list(JOINT_NAMES),
        "boundaries": [],
    }
    prov_path = root / "meta" / "d1_l1_provenance.json"
    sources = json.loads(prov_path.read_text())["sources"] if prov_path.exists() else []
    src_cache: dict = {}
    for ep in range(ds.num_episodes):
        e = ds.meta.episodes[ep]
        lo, hi = int(e["dataset_from_index"]), int(e["dataset_to_index"])
        for idx in (lo, (lo + hi) // 2, hi - 1):
            s = ds[idx]
            row = {
                "episode": ep, "index": idx, "frame_index": int(s["frame_index"]),
                "episode_index_ok": int(s["episode_index"]) == ep,
                "finite": bool(torch.isfinite(s["observation.state"]).all() and torch.isfinite(s["action"]).all()),
                "images": {k: list(s[k].shape) for k in ds.meta.camera_keys},
            }
            if ep < len(sources):  # merged order = source order; compare with the untouched source
                src = sources[ep]
                if src["name"] not in src_cache:
                    src_cache[src["name"]] = LeRobotDataset(f"local/{src['name']}", root=Path(src["root"]))
                sds = src_cache[src["name"]]
                t = sds[int(s["frame_index"])]
                row["state_equal_source"] = bool(torch.equal(t["observation.state"], s["observation.state"]))
                row["action_equal_source"] = bool(torch.equal(t["action"], s["action"]))
                row["image_mean_abs_diff_vs_source"] = {
                    k: float((t[k] - s[k]).abs().mean()) for k in ds.meta.camera_keys
                }
            rep["boundaries"].append(row)
    ok = all(
        r["episode_index_ok"] and r["finite"]
        and r.get("state_equal_source", True) and r.get("action_equal_source", True)
        and all(v < 1e-3 for v in r.get("image_mean_abs_diff_vs_source", {}).values())
        for r in rep["boundaries"]
    )
    rep["status"] = "pass" if ok and rep["state_names_match_contract"] else "fail"
    return rep


def stage_train(root: Path, repo_id: str, run: Path, steps: int, batch: int) -> dict:
    out = run / "train"
    cmd = [
        str(VENV_BIN / "lerobot-train"),
        f"--dataset.repo_id={repo_id}", f"--dataset.root={root}",
        "--policy.type=act", "--policy.device=cpu", "--policy.push_to_hub=false", *TINY_ACT,
        f"--steps={steps}", f"--batch_size={batch}", "--num_workers=0", f"--save_freq={steps}",
        "--log_freq=1", "--eval_freq=0", "--wandb.enable=false", f"--output_dir={out}",
    ]
    t0 = time.time()
    with open(run / "train.log", "w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                              env={**os.environ, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""})
    text = (run / "train.log").read_text(errors="replace")
    losses = [float(x) for x in re.findall(r"step:\d+ .*?loss:([-\d.eE+naif]+)", text)]
    ckpt = out / "checkpoints" / "last" / "pretrained_model"
    ok = proc.returncode == 0 and ckpt.exists() and len(losses) == steps and all(math.isfinite(x) for x in losses)
    return {"status": "pass" if ok else "fail", "command": cmd, "returncode": proc.returncode,
            "seconds": round(time.time() - t0, 1), "losses": losses, "checkpoint": str(ckpt),
            "checkpoint_files": sorted(p.name for p in ckpt.iterdir()) if ckpt.exists() else []}


def load_policy(ckpt: Path):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = "cpu"
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(ckpt))
    return cfg, policy, pre, post


def stage_infer(root: Path, repo_id: str, ckpt: Path) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.control_utils import predict_action

    cfg, policy, pre, post = load_policy(ckpt)
    ds = LeRobotDataset(repo_id, root=root)
    rows = []
    for ep in range(ds.num_episodes):
        e = ds.meta.episodes[ep]
        for idx in (int(e["dataset_from_index"]), int(e["dataset_to_index"]) - 1):
            s = ds[idx]
            obs = {"observation.state": s["observation.state"].numpy()}
            obs.update({k: _to_hwc_uint8(s[k]) for k in ds.meta.camera_keys})
            policy.reset()
            a = predict_action(obs, policy, torch.device("cpu"), pre, post, use_amp=False, task=s["task"])
            policy.reset()
            b = predict_action(obs, policy, torch.device("cpu"), pre, post, use_amp=False, task=s["task"])
            a = a.numpy().reshape(-1)
            rows.append({"episode": ep, "index": idx, "shape": list(a.shape), "finite": bool(np.isfinite(a).all()),
                         "repeatable": bool(np.allclose(a, b.numpy().reshape(-1))),
                         "abs_err_vs_dataset_action_deg_mean": float(np.abs(a - s["action"].numpy()).mean())})
    ok = all(r["shape"] == [N_JOINTS] and r["finite"] and r["repeatable"] for r in rows)
    return {"status": "pass" if ok else "fail", "policy_type": cfg.type,
            "input_features": sorted(cfg.input_features), "output_features": sorted(cfg.output_features),
            "samples": rows, "note": "error vs dataset action recorded, not judged (performance out of scope)"}


def stage_robot_loop(ckpt: Path, steps: int = 5) -> dict:
    from orca_core import OrcaHandConfig
    from lerobot.datasets.utils import build_dataset_frame, hw_to_dataset_features
    from lerobot.policies.utils import make_robot_action
    from lerobot.utils.control_utils import predict_action

    from hardware import FakeNero, FakeOrca, NeroOutput, OrcaOutput

    from .contract import ORCA_JOINTS
    from .robot import ExistingSafetyPathBackend, NeroOrcaRobot, NeroOrcaRobotConfig

    class SyntheticRgb:
        def __init__(self, shape):
            self.shape = shape

        def read(self):
            return np.random.default_rng(0).integers(0, 255, self.shape, dtype=np.uint8), time.monotonic()

    hand_cfg = OrcaHandConfig.from_config_path(
        config_path=str(Path(__file__).resolve().parent.parent / "config" / "orcahand_right" / "config.yaml"))
    nero_dev, orca_dev = FakeNero(), FakeOrca(hand_cfg, {j: 0.0 for j in ORCA_JOINTS})
    nero, orca = NeroOutput("shadow", nero_dev, 20), OrcaOutput("shadow", orca_dev)
    nero.connect()
    orca.connect()
    robot = NeroOrcaRobot(NeroOrcaRobotConfig(dispatch="no_send"),
                          backend=ExistingSafetyPathBackend(nero, orca),
                          cameras={c.key: SyntheticRgb(c.shape) for c in CAMERAS})
    robot.connect()
    _, policy, pre, post = load_policy(ckpt)
    obs_features = hw_to_dataset_features(robot.observation_features, "observation")
    act_features = hw_to_dataset_features(robot.action_features, "action")
    policy.reset()
    rows = []
    for _ in range(steps):
        obs = robot.get_observation()
        frame = build_dataset_frame(obs_features, obs, prefix="observation")
        a = predict_action(frame, policy, torch.device("cpu"), pre, post, use_amp=False,
                           task="synthetic two-view contract check", robot_type=robot.robot_type)
        action = make_robot_action(a, act_features)
        delivered = robot.send_action(action)
        rec = robot.last_dispatch
        rows.append({"requested_finite": bool(np.isfinite(rec.requested).all()),
                     "delivered_all_nan": bool(all(math.isnan(v) for v in delivered.values())),
                     "status": [rec.nero_status, rec.orca_status],
                     "obs_valid": robot.last_observation_meta.valid})
    ok = (all(r["requested_finite"] and r["delivered_all_nan"] and r["status"] == ["not_sent", "not_sent"]
              and r["obs_valid"] for r in rows) and nero_dev.sent == [] and orca_dev.sent == []
          and not nero_dev.enabled and not orca_dev.enabled)
    return {"status": "pass" if ok else "fail", "steps": rows,
            "device_sends": [len(nero_dev.sent), len(orca_dev.sent)],
            "observation_features_to_dataset": {k: list(v["shape"]) for k, v in obs_features.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()
    if args.run.exists():
        raise SystemExit(f"{args.run} exists; choose a new --run")
    require_usable(args.dataset)  # incomplete D1 recording: refused before any loader / output
    args.run.mkdir(parents=True)
    repo_id = args.repo_id or f"local/{args.dataset.name}"
    report: dict = {"task": "D1-L1-OFFLINE-01 ACT smoke", "started": time.strftime("%F %T"),
                    "argv": sys.argv, "versions": versions(), "stages": {}}

    def run_stage(name, fn, *a):
        try:
            report["stages"][name] = fn(*a)
        except Exception as exc:
            report["stages"][name] = {"status": "fail", "error": repr(exc), "traceback": traceback.format_exc()}
        print(f"[{name}] {report['stages'][name]['status']}")
        return report["stages"][name]["status"] == "pass"

    ok = run_stage("dataset_load_replay", stage_dataset, args.dataset, repo_id)
    ok = ok and run_stage("train_checkpoint", stage_train, args.dataset, repo_id, args.run, args.steps, args.batch_size)
    ckpt = args.run / "train" / "checkpoints" / "last" / "pretrained_model"
    ok = ok and run_stage("reload_offline_inference", stage_infer, args.dataset, repo_id, ckpt)
    cams = report["stages"]["dataset_load_replay"].get("camera_keys", [])
    if ok and sorted(cams) == sorted(c.dataset_key for c in CAMERAS):
        ok = run_stage("robot_no_send_loop", stage_robot_loop, ckpt)
    else:
        report["stages"]["robot_no_send_loop"] = {
            "status": "skipped", "reason": f"dataset views {cams} are not the contract views; see fake_two_view run"}
    report["result"] = "pass" if ok else "fail"
    (args.run / "smoke_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"result={report['result']} report={args.run / 'smoke_report.json'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
