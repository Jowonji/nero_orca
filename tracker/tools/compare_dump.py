#!/usr/bin/env python3
"""Compare the official SDK's pose log (vut_dump CSV) with tracker.listen's npz, pose by pose.

Run both against the same daemon at the same time, then:

    $PY -m tracker.tools.compare_dump sdk.csv py.npz

Poses are joined on (device_id, timestamp_ns). Reports how many matched, which side missed
poses, the largest position/quaternion difference (float32 on the wire, so expect ~1e-7), and
the receive-time difference between the two clients.
"""

from __future__ import annotations

import argparse
import csv

import numpy as np


def load_sdk(path: str) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray, int]]:
    out: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, int]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["kind"] != "pose":
                continue
            key = (int(row["device_id"]), int(row["timestamp_ns"]))
            pos = np.array([float(row[k]) for k in ("px", "py", "pz")])
            quat = np.array([float(row[k]) for k in ("qx", "qy", "qz", "qw")])
            out[key] = (pos, quat, int(row["recv_ns"]))
    return out


def compare(sdk_csv: str, py_npz: str) -> dict[str, float]:
    sdk = load_sdk(sdk_csv)
    z = np.load(py_npz)
    py = {
        (int(d), int(t)): (p, q, int(r))
        for d, t, p, q, r in zip(z["device_id"], z["timestamp_ns"], z["position"],
                                 z["orientation_xyzw"], z["recv_ns"], strict=True)
    }
    common = sorted(set(sdk) & set(py))
    # Only the time window both clients were connected for counts as "missed".
    lo = max(min(k[1] for k in sdk), min(k[1] for k in py)) if sdk and py else 0
    hi = min(max(k[1] for k in sdk), max(k[1] for k in py)) if sdk and py else 0
    sdk_only = [k for k in sdk if k not in py and lo <= k[1] <= hi]
    py_only = [k for k in py if k not in sdk and lo <= k[1] <= hi]
    res: dict[str, float] = {
        "sdk_poses": float(len(sdk)),
        "py_poses": float(len(py)),
        "matched": float(len(common)),
        "sdk_only_in_overlap": float(len(sdk_only)),
        "py_only_in_overlap": float(len(py_only)),
    }
    if common:
        dp = np.array([np.abs(sdk[k][0] - py[k][0]).max() for k in common])
        # The Python side renormalises the quaternion; compare up to sign after normalising both.
        dq = []
        for k in common:
            a = sdk[k][1] / np.linalg.norm(sdk[k][1])
            b = py[k][1]
            dq.append(min(np.abs(a - b).max(), np.abs(a + b).max()))
        dr = np.array([(py[k][2] - sdk[k][2]) * 1e-6 for k in common])
        res.update({
            "max_pos_diff_m": float(dp.max()),
            "max_quat_diff": float(max(dq)),
            "recv_py_minus_sdk_ms_mean": float(dr.mean()),
            "recv_py_minus_sdk_ms_p95": float(np.percentile(dr, 95)),
        })
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sdk_csv")
    parser.add_argument("py_npz")
    args = parser.parse_args()
    for k, v in compare(args.sdk_csv, args.py_npz).items():
        print(f"{k:28s} {v:.9g}")


if __name__ == "__main__":
    main()
