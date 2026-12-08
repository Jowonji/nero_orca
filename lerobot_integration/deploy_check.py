"""Deployment manifest: full code SHA, code and dataset file hashes, contract schema; made here, checked there.

    # dev PC (user, via make_bundle.sh): from the code tree at the reviewed commit
    python -m lerobot_integration.deploy_check make --code-sha <40-hex reviewed sha> --code-root <code dir> \
        --dataset <lerobot root> [--dataset <root2> ...] --out manifest.json
    # A6000 (user): after sha256sum -c and unpacking
    python -m lerobot_integration.deploy_check check --manifest manifest.json \
        --dataset-base <dir holding the dataset folders> --code-root <unpacked code dir> [--out check.json]

Imports no lerobot / torch (contract.py needs numpy only); run it with the new env's python.

Code: ``CODE_SHA`` must equal the manifest's full 40-hex SHA exactly, and every file under the code
root (``__pycache__`` ignored) must match the manifest hash; missing, extra or changed files fail.

Datasets are classified, and each class has its own checks (meta/info.json):

    legacy_one_view       October conversion: exactly one RGB view, no timing column, no D1
                          recording file. Path check for real RGB only; not the multiview contract.
    d1_multiview_timing   both contract views with contract shapes, ``timing.monotonic_s`` float64
                          shape [10] with the contract TIMING_NAMES, meta/d1_multiview/recording.json
                          with status "complete" (finalized), no save_failed, accepted_episodes =
                          total_episodes (contract.d1_problems, the same gate the loaders use).
    unknown               anything else -> problem.

Both classes need 24-D float32 state/action with the contract joint names and order. The class is
stored in the manifest and must be the same on the server. Exit code 1 when anything differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from .contract import CAMERA_BY_KEY, JOINT_NAMES, N_JOINTS, TIMING_KEY, TIMING_NAMES, d1_problems

CHUNK = 1 << 20
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def file_hashes(root: Path, skip_pycache: bool = False) -> dict[str, dict]:
    return {str(p.relative_to(root)): {"sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted(root.rglob("*"))
            if p.is_file() and not (skip_pycache and "__pycache__" in p.parts)}


def _diff(want: dict, got: dict) -> dict[str, list[str]]:
    return {"missing": sorted(set(want) - set(got)), "extra": sorted(set(got) - set(want)),
            "changed": sorted(k for k in set(got) & set(want) if got[k]["sha256"] != want[k]["sha256"])}


def schema(root: Path) -> dict:
    info = json.loads((root / "meta" / "info.json").read_text())
    feats = info["features"]
    cams = {k: list(feats[k]["shape"]) for k in feats if feats[k]["dtype"] in ("video", "image")}
    out: dict = {"fps": info["fps"], "total_episodes": info["total_episodes"], "total_frames": info["total_frames"],
                 "codebase_version": info.get("codebase_version"), "robot_type": info.get("robot_type"),
                 "cameras": cams, "units": "deg (contract.py)"}
    problems = []
    for key in ("observation.state", "action"):
        f = feats.get(key)
        if f is None:
            problems.append(f"{key} missing")
            continue
        if list(f["shape"]) != [N_JOINTS] or f["dtype"] != "float32":
            problems.append(f"{key}: {f['dtype']} {f['shape']}, expected float32 [{N_JOINTS}]")
        if f.get("names") != list(JOINT_NAMES):
            problems.append(f"{key}: joint names / order differ from the contract")

    contract_keys = {c.dataset_key: c for c in CAMERA_BY_KEY.values()}
    timing = feats.get(TIMING_KEY)
    rec_path = root / "meta" / "d1_multiview" / "recording.json"
    if sorted(cams) == sorted(contract_keys) and (timing is not None or rec_path.exists()):
        out["contract"] = "d1_multiview_timing"
        for k, shape in cams.items():
            if shape != list(contract_keys[k].shape):
                problems.append(f"{k}: shape {shape}, contract {list(contract_keys[k].shape)}")
        problems += d1_problems(root)[1]  # timing dtype / shape / names, status complete, no save_failed
        if rec_path.exists():
            try:
                rec = json.loads(rec_path.read_text())
                out["d1_recording"] = {k: rec.get(k) for k in ("status", "action_label", "real_training_eligible",
                                                               "dispatch", "backend_modes", "accepted_episodes",
                                                               "attempts")}
                out["d1_recording"]["camera_provenance"] = {k: v["provenance"] for k, v in rec["cameras"].items()}
            except (ValueError, KeyError, TypeError):
                pass  # already a problem from d1_problems or schema mismatch
    elif len(cams) == 1 and timing is None and not rec_path.exists():
        out["contract"] = "legacy_one_view"
        out["note"] = "October-style one real RGB view: RGB path check only, not the D1 multiview / timing contract"
    else:
        out["contract"] = "unknown"
        problems.append(f"neither legacy_one_view nor d1_multiview_timing (views {sorted(cams)}, "
                        f"timing column {'present' if timing else 'absent'})")
    out["problems"] = problems
    return out


def make(code_sha: str, code_root: Path, datasets: list[Path]) -> dict:
    if not FULL_SHA.match(code_sha):
        raise SystemExit(f"--code-sha {code_sha!r} must be the full 40-hex lowercase commit SHA")
    if not (code_root / "lerobot_integration").is_dir():
        raise SystemExit(f"{code_root} has no lerobot_integration/")
    return {"code_sha": code_sha, "code_files": file_hashes(code_root, skip_pycache=True),
            "contract": {"joint_names": list(JOINT_NAMES), "units": "deg", "timing_names": list(TIMING_NAMES)},
            "datasets": {p.name: {"schema": schema(p), "files": file_hashes(p)} for p in datasets}}


def check(manifest: dict, dataset_base: Path, code_root: Path) -> dict:
    rep: dict = {"datasets": {}, "problems": []}
    want_sha = manifest.get("code_sha", "")
    f = code_root / "CODE_SHA"
    got_sha = f.read_text().strip() if f.exists() else None
    rep["code_sha"] = {"manifest": want_sha, "code_root": got_sha}
    if not FULL_SHA.match(want_sha) or got_sha != want_sha:
        rep["problems"].append(f"code SHA {got_sha} != manifest {want_sha} (full 40-hex match required)")
    if "code_files" not in manifest:
        rep["problems"].append("manifest has no code_files (made by an old deploy_check)")
    else:
        d = _diff(manifest["code_files"], file_hashes(code_root, skip_pycache=True))
        rep["code_files"] = d
        for key, v in d.items():
            if v:
                rep["problems"].append(f"code: {len(v)} {key} files {v[:5]}")
    if manifest.get("contract", {}).get("joint_names") != list(JOINT_NAMES) \
            or manifest.get("contract", {}).get("timing_names") != list(TIMING_NAMES):
        rep["problems"].append("contract in this code differs from the manifest")
    for name, want in manifest["datasets"].items():
        root = dataset_base / name
        d: dict = {"root": str(root)}
        rep["datasets"][name] = d
        if not root.is_dir():
            rep["problems"].append(f"{name}: missing at {root}")
            continue
        d.update(_diff(want["files"], file_hashes(root)))
        for key in ("missing", "extra", "changed"):
            if d[key]:
                rep["problems"].append(f"{name}: {len(d[key])} {key} files")
        sch = schema(root)
        d["contract"] = sch["contract"]
        d["schema_equal_manifest"] = sch == want["schema"]
        d["schema_problems"] = sch["problems"]
        if not d["schema_equal_manifest"]:
            rep["problems"].append(f"{name}: schema / contract class differs from manifest")
        if sch["problems"]:
            rep["problems"].append(f"{name}: contract problems {sch['problems']}")
    rep["status"] = "pass" if not rep["problems"] else "fail"
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--code-sha", required=True)
    m.add_argument("--code-root", type=Path, required=True)
    m.add_argument("--dataset", type=Path, action="append", required=True)
    m.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--manifest", type=Path, required=True)
    c.add_argument("--dataset-base", type=Path, required=True)
    c.add_argument("--code-root", type=Path, required=True)
    c.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out
    if out is not None and out.exists():
        raise SystemExit(f"{out} exists; choose a new --out (nothing is overwritten)")
    if args.cmd == "make":
        man = make(args.code_sha, args.code_root, args.dataset)
        bad = {n: d["schema"]["problems"] for n, d in man["datasets"].items() if d["schema"]["problems"]}
        if bad:
            print(f"contract problems, manifest not written: {bad}", file=sys.stderr)
            sys.exit(1)
        out.write_text(json.dumps(man, indent=2, ensure_ascii=False))
        print(json.dumps({n: d["schema"] for n, d in man["datasets"].items()}, indent=2, ensure_ascii=False))
        return
    rep = check(json.loads(args.manifest.read_text()), args.dataset_base, args.code_root)
    text = json.dumps(rep, indent=2, ensure_ascii=False)
    if out:
        out.write_text(text)
    print(text)
    sys.exit(0 if rep["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
