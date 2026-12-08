"""SmolVLA compatibility smoke: stage by stage, recording a concrete blocker where one stops it.

    python -m lerobot_integration.smoke_vla --dataset datasets/d1_l1_offline_01/lerobot/fake_two_view \
        --out datasets/d1_l1_offline_01/runs/smolvla_fake_two_view.json \
        [--rename '{"observation.images.global_rgb": "observation.images.camera1", ...}']

Stages:
  env                 transformers, cached weights, usable CUDA
  config_features     SmolVLAConfig from the dataset features; 24-D state/action vs max_state/action_dim
                      (32), camera count
  preprocess          the SmolVLA preprocessor steps except the tokenizer (rename, batch, newline,
                      device, normalize) on a DataLoader batch (2) with its action chunk
  tokenizer           SmolVLM2 tokenizer on the task string        (needs transformers + tokenizer files)
  train_checkpoint    1-step fine-tune from lerobot/smolvla_base    (needs transformers + weights; GPU server)
  no_drive_inference  reload + select_action, (24,) finite          (same; Thor)

This PC's robot-control venv gets no new dependency and nothing is downloaded here; the blocked
stages are prepared as server / Thor commands in README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch

from .contract import N_JOINTS, require_usable
from .smoke_act import versions

VLM = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
BASE = "lerobot/smolvla_base"


def _hf_cached(repo: str) -> bool:
    from huggingface_hub.constants import HF_HUB_CACHE

    return (Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}").exists()


def stage_env() -> dict:
    from lerobot.utils.import_utils import _transformers_available

    v = versions()
    blockers = []
    if not _transformers_available:
        blockers.append("transformers not installed in the robot-control venv (installing needs approval)")
    for repo in (BASE, VLM):
        if not _hf_cached(repo):
            blockers.append(f"{repo} not in the local HF cache (download needs approval)")
    if v.get("cuda_available") is not True:
        blockers.append(f"no usable CUDA on this PC ({v.get('cuda_available')})")
    return {"status": "pass" if not blockers else "blocked", "blockers": blockers, "versions": v}


def build_config(ds_meta, rename: dict[str, str]):
    from lerobot.configs.types import FeatureType
    from lerobot.datasets.utils import dataset_to_policy_features
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    feats = dataset_to_policy_features(ds_meta.features)
    feats = {rename.get(k, k): v for k, v in feats.items()}
    cfg = SmolVLAConfig(
        device="cpu",
        input_features={k: f for k, f in feats.items() if f.type is not FeatureType.ACTION},
        output_features={k: f for k, f in feats.items() if f.type is FeatureType.ACTION},
    )
    cfg.validate_features()
    return cfg


def stage_config(ds, rename: dict[str, str]) -> dict:
    cfg = build_config(ds.meta, rename)
    state_dim = cfg.robot_state_feature.shape[0]
    action_dim = cfg.action_feature.shape[0]
    lengths = [int(e["length"]) for e in ds.meta.episodes]
    checks = {
        "state_dim_24": state_dim == N_JOINTS,
        "action_dim_24": action_dim == N_JOINTS,
        "state_fits_max_state_dim": state_dim <= cfg.max_state_dim,
        "action_fits_max_action_dim": action_dim <= cfg.max_action_dim,
        "has_camera": len(cfg.image_features) > 0,
    }
    return {
        "status": "pass" if all(checks.values()) else "fail", "checks": checks,
        "image_features": {k: list(v.shape) for k, v in cfg.image_features.items()},
        "state_dim": state_dim, "action_dim": action_dim,
        "max_state_dim": cfg.max_state_dim, "max_action_dim": cfg.max_action_dim,
        "chunk_size": cfg.chunk_size, "resize_imgs_with_padding": list(cfg.resize_imgs_with_padding),
        "empty_cameras": cfg.empty_cameras, "episode_lengths": lengths,
        "episodes_shorter_than_chunk": sum(n < cfg.chunk_size for n in lengths),  # padded via action_is_pad
        "note": "padding 24 -> 32 and image resize happen inside the model (needs transformers)",
    }


def stage_preprocess(root: Path, repo_id: str, rename: dict[str, str]) -> dict:
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.smolvla.processor_smolvla import SmolVLANewLineProcessor
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        DeviceProcessorStep,
        NormalizerProcessorStep,
        PolicyProcessorPipeline,
        RenameObservationsProcessorStep,
    )

    meta = LeRobotDatasetMetadata(repo_id, root=root)
    cfg = build_config(meta, rename)
    ds = LeRobotDataset(repo_id, root=root, delta_timestamps=resolve_delta_timestamps(cfg, meta))
    stats = {rename.get(k, k): v for k, v in meta.stats.items()}
    pipe = PolicyProcessorPipeline(steps=[
        RenameObservationsProcessorStep(rename_map=rename),
        AddBatchDimensionProcessorStep(),
        SmolVLANewLineProcessor(),
        DeviceProcessorStep(device="cpu"),
        NormalizerProcessorStep(features={**cfg.input_features, **cfg.output_features},
                                norm_map=cfg.normalization_mapping, stats=stats),
    ])
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False)))  # as in training
    out = pipe(batch)
    shapes = {k: list(v.shape) for k, v in out.items() if isinstance(v, torch.Tensor)}
    finite = all(bool(torch.isfinite(v).all()) for v in out.values() if isinstance(v, torch.Tensor) and v.is_floating_point())
    n_obs = 1 if cfg.observation_delta_indices is None else len(cfg.observation_delta_indices)
    state_ok = shapes.get("observation.state") in ([2, N_JOINTS], [2, n_obs, N_JOINTS])  # [B, n_obs, 24] with delta indices
    ok = (finite and state_ok
          and shapes.get("action") == [2, cfg.chunk_size, N_JOINTS]
          and all(k in shapes for k in cfg.image_features))
    return {"status": "pass" if ok else "fail", "shapes": shapes, "finite": finite,
            "task": out.get("task"), "skipped_step": "TokenizerProcessorStep (needs transformers)"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rename", default="{}", help="JSON dataset key -> policy key")
    args = ap.parse_args()
    require_usable(args.dataset)  # incomplete D1 recording: refused before any loader
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    repo_id = args.repo_id or f"local/{args.dataset.name}"
    rename = json.loads(args.rename)
    report: dict = {"task": "D1-L1-OFFLINE-01 SmolVLA smoke", "started": time.strftime("%F %T"),
                    "argv": sys.argv, "candidate": BASE, "rename": rename, "stages": {}}

    def run(name, fn, *a):
        try:
            report["stages"][name] = fn(*a)
        except Exception as exc:
            report["stages"][name] = {"status": "fail", "error": repr(exc), "traceback": traceback.format_exc()}
        print(f"[{name}] {report['stages'][name]['status']}")

    run("env", stage_env)
    ds = LeRobotDataset(repo_id, root=args.dataset)
    run("config_features", stage_config, ds, rename)
    run("preprocess", stage_preprocess, args.dataset, repo_id, rename)
    blockers = report["stages"]["env"].get("blockers", [])
    for name in ("tokenizer", "train_checkpoint", "no_drive_inference"):
        report["stages"][name] = {"status": "blocked", "blockers": blockers,
                                  "prepared": "README.md, SmolVLA server / Thor commands"} if blockers else {
            "status": "not_run", "reason": "environment available; run the README server commands"}
        print(f"[{name}] {report['stages'][name]['status']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(f"report={args.out}")


if __name__ == "__main__":
    main()
