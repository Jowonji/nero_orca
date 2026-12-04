"""Tracker world → Nero base calibration (pure functions, no I/O except the config file).

Frames
- **Tracker world (W)**: VIVE Hub map frame, OpenVR convention, right-handed, metres, **+y up**
  (gravity axis is known), origin and heading fixed by the map, i.e. arbitrary w.r.t. the robot.
- **Tracker local (T)**: the tracker body; pose ``(p_WT, R_WT)`` from ``TrackerPose``.
- **Wrist point (H)**: the operator's wrist centre, a fixed offset ``t_TH`` in T (``pivot``).
- **Nero base (B)**: ``models/nero_orca_scene.xml`` world = robot base, +z up, the robot faces −x,
  so its right is +y (``arm_ik.PICK_HOME_EE`` sits at x = −0.52).

``R_BW = R_yaw(ψ) · R_UP``: ``R_UP`` turns OpenVR y-up into z-up; ψ comes from the X/Y line
calibration, in which the operator moves the hand along the direction that should drive the robot
hand **forward (base −x)** and then **to the robot's right (base +y)**. Only the horizontal parts of
the two moves are used; their angle and vertical share are reported as quality.

Output of ``CalibratedTracker.wrist_in_base``: the wrist point and the tracker orientation expressed
in B, **unscaled and unanchored**. The arm IK (``arm_ik`` robot-frame input) does the anchoring,
scaling, filtering, clamping and rate limiting exactly once; nothing here duplicates that.

Rotation offset: the IK follows the orientation *change* ``R_t · R_t0ᵀ`` (a world-frame delta),
which is the same for every frame rigidly attached to the hand, so the tracker-to-hand rotation
cancels and is not applied. ``R_TN`` (tracker → neutral hand pose, ``neutral`` step) is stored for
diagnostics and for a future absolute-orientation mode only.
"""

from __future__ import annotations

import datetime as _dt
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_CONFIG = Path(
    os.environ.get("NERO_ORCA_TRACKER_CONFIG", Path.home() / ".config" / "nero_orca" / "tracker.yaml")
)

# OpenVR (x right, y up, z back) → z-up intermediate: (x, y, z) -> (x, -z, y), a +90° turn about x.
R_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

BASE_FORWARD = np.array([-1.0, 0.0])  # robot faces −x (horizontal components in B)
BASE_RIGHT = np.array([0.0, 1.0])

MIN_LINE_M = 0.08  # a calibration move shorter than this is rejected
MAX_VERTICAL_SHARE = 0.5  # |vertical| / |move| above this is rejected (not a horizontal move)
MAX_ORTHO_ERR_DEG = 30.0  # forward vs right moves must be 90° ± this
MAX_PIVOT_RMS_M = 0.02
MAX_PIVOT_STD_M = 0.005  # 1-sigma uncertainty of the mount offset, worst axis
PIVOT_INDEPENDENT_HZ = 10.0  # 124 Hz samples are strongly correlated; count ~10 independent per second


class CalibrationError(ValueError):
    pass


# --------------------------------------------------------------------------- rotations


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_to_matrix(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64)
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(r: np.ndarray) -> np.ndarray:
    """Unit quaternion (x, y, z, w), w >= 0."""
    m = np.asarray(r, dtype=np.float64)
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0.0, 0.0, 0.0, 0.0]
        q[i] = 0.25 * s
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
        q[3] = (m[k, j] - m[j, k]) / s
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def rotation_angle_deg(r: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))))


# --------------------------------------------------------------------------- yaw (X/Y lines)


@dataclass(frozen=True)
class YawResult:
    yaw_rad: float
    forward_len_m: float
    right_len_m: float
    forward_vertical_share: float
    right_vertical_share: float
    ortho_err_deg: float  # |angle(forward, right) − 90°|
    residual_deg: float  # mean angular misfit of the two moves after the fit

    @property
    def r_bw(self) -> np.ndarray:
        return rot_z(self.yaw_rad) @ R_UP


def _horizontal(move_w: np.ndarray, name: str) -> tuple[np.ndarray, float, float]:
    v = R_UP @ np.asarray(move_w, dtype=np.float64)  # z-up, still un-yawed
    length = float(np.linalg.norm(v))
    if length < MIN_LINE_M:
        raise CalibrationError(f"{name} move is {length * 100:.1f} cm; move at least {MIN_LINE_M * 100:.0f} cm")
    share = abs(v[2]) / length
    if share > MAX_VERTICAL_SHARE:
        raise CalibrationError(f"{name} move is {share * 100:.0f}% vertical; keep it horizontal")
    return v[:2], length, share


def estimate_yaw(forward_move_w: np.ndarray, right_move_w: np.ndarray) -> YawResult:
    """ψ such that rot_z(ψ)·R_UP maps the forward move to base −x and the right move to base +y.

    2-D Procrustes over the two unit directions (equal weight), so neither move dominates.
    """
    f, f_len, f_share = _horizontal(forward_move_w, "forward")
    r, r_len, r_share = _horizontal(right_move_w, "right")
    f_u, r_u = f / np.linalg.norm(f), r / np.linalg.norm(r)
    angle = math.degrees(math.acos(float(np.clip(f_u @ r_u, -1.0, 1.0))))
    ortho = abs(angle - 90.0)
    cross = f_u[0] * r_u[1] - f_u[1] * r_u[0]
    # forward × right must point down (forward=-x, right=+y gives -x × +y = -z)
    if cross > 0:
        raise CalibrationError("right move is to the operator's left of forward; redo the right move")
    if ortho > MAX_ORTHO_ERR_DEG:
        raise CalibrationError(f"forward and right moves are {angle:.0f}° apart; they must be ~90°")
    # maximise Σ target·R(ψ)·source  →  ψ = atan2(Σ cross, Σ dot)
    src = (f_u, r_u)
    dst = (BASE_FORWARD, BASE_RIGHT)
    s_dot = sum(float(a @ b) for a, b in zip(src, dst))
    s_cross = sum(float(a[0] * b[1] - a[1] * b[0]) for a, b in zip(src, dst))
    yaw = math.atan2(s_cross, s_dot)
    rz = rot_z(yaw)[:2, :2]
    resid = np.mean([
        math.degrees(math.acos(float(np.clip((rz @ a) @ b, -1.0, 1.0)))) for a, b in zip(src, dst)
    ])
    return YawResult(yaw, f_len, r_len, f_share, r_share, ortho, float(resid))


def wrist_point_w(p_wt: np.ndarray, r_wt: np.ndarray, t_th: np.ndarray) -> np.ndarray:
    """Wrist point in tracker world: ``p + R t`` (``t`` = mount offset in the tracker frame)."""
    return np.asarray(p_wt, dtype=np.float64) + np.asarray(r_wt, dtype=np.float64) @ np.asarray(t_th, dtype=np.float64)


def yaw_from_captures(captures: list[tuple[np.ndarray, np.ndarray]], t_th: np.ndarray) -> tuple[YawResult, float]:
    """Yaw from the four still captures (start, forward, start again, right), each ``(p_WT, R_WT)``.

    The moves are taken between **wrist points** (``t_th`` = 0 falls back to the tracker origin), so
    a hand that turns while it is carried does not bend the measured direction: the tracker sits a
    few cm from the wrist, and a 50° turn alone would move it ~6 cm. Returns (result, return error m).
    """
    if len(captures) != 4:
        raise CalibrationError(f"need 4 captures (start, forward, start, right), got {len(captures)}")
    s0, f, s1, r = (wrist_point_w(p, rot, t_th) for p, rot in captures)
    return estimate_yaw(f - s0, r - s1), float(np.linalg.norm(s1 - s0))


# --------------------------------------------------------------------------- pivot (mount offset)


@dataclass(frozen=True)
class PivotResult:
    t_th: np.ndarray  # wrist point in tracker frame (m)
    pivot_w: np.ndarray  # wrist point in tracker world during the calibration (m)
    rms_m: float
    rotation_span_deg: float
    samples: int
    t_std: np.ndarray  # 1-sigma uncertainty of t_th per tracker axis (m)

    @property
    def max_std_m(self) -> float:
        return float(np.max(self.t_std))


def solve_pivot(
    positions_w: np.ndarray, rotations_w: np.ndarray, min_span_deg: float = 30.0, rate_hz: float = 124.0
) -> PivotResult:
    """Least-squares ``p_i + R_i t = c`` for the fixed wrist point (``t`` in T, ``c`` in W).

    ``t_std``: σ²(AᵀA)⁻¹ with σ from the residual, inflated by √(rate / PIVOT_INDEPENDENT_HZ) because
    consecutive samples are not independent; a small rotation range shows up as a large ``t_std``
    even when the residual is small."""
    p = np.asarray(positions_w, dtype=np.float64).reshape(-1, 3)
    r = np.asarray(rotations_w, dtype=np.float64).reshape(-1, 3, 3)
    if len(p) < 20:
        raise CalibrationError(f"only {len(p)} valid samples for the pivot; need >= 20")
    span = max(rotation_angle_deg(r[i] @ r[0].T) for i in range(len(r)))
    if span < min_span_deg:
        raise CalibrationError(f"wrist only rotated {span:.0f}°; rotate at least {min_span_deg:.0f}°")
    a = np.concatenate([r, -np.broadcast_to(np.eye(3), r.shape)], axis=2).reshape(-1, 6)
    b = -p.reshape(-1)
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    t, c = x[:3], x[3:]
    resid = (p + np.einsum("nij,j->ni", r, t)) - c
    rms = float(math.sqrt(float(np.mean(np.sum(resid**2, axis=1)))))
    dof = max(a.shape[0] - 6, 1)
    sigma2 = float(np.sum(resid**2)) / dof
    cov = sigma2 * np.linalg.inv(a.T @ a) * max(rate_hz / PIVOT_INDEPENDENT_HZ, 1.0)
    t_std = np.sqrt(np.clip(np.diag(cov)[:3], 0.0, None))
    return PivotResult(t, c, rms, span, len(p), t_std)


# --------------------------------------------------------------------------- applying it


@dataclass
class TrackerCalibration:
    serial: str = ""
    yaw_rad: float = 0.0
    t_th: np.ndarray = field(default_factory=lambda: np.zeros(3))  # mount offset, tracker frame
    r_tn: np.ndarray = field(default_factory=lambda: np.eye(3))  # neutral hand pose in tracker frame
    translation_scale: float = 1.0  # read by the arm IK (robot-frame input), never applied here
    mount: str = ""  # free text, e.g. "back of right hand"
    created: str = ""
    quality: dict = field(default_factory=dict)
    forearm: dict | None = None  # tracker.wrist_flex.ForearmCalibration.to_dict(), tracker mode wrist

    @property
    def r_bw(self) -> np.ndarray:
        return rot_z(self.yaw_rad) @ R_UP

    def wrist_in_base(self, p_wt: np.ndarray, q_wt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(wrist point in B [m], tracker orientation in B [3x3]); no anchor, no scale."""
        r_wt = quat_to_matrix(q_wt)
        p_wh = np.asarray(p_wt, dtype=np.float64) + r_wt @ self.t_th
        r_bw = self.r_bw
        return r_bw @ p_wh, r_bw @ r_wt

    # ------------------------------------------------------------- persistence

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "serial": self.serial,
            "mount": self.mount,
            "created": self.created or _dt.datetime.now().isoformat(timespec="seconds"),
            "frames": "tracker world = OpenVR (y up); base = Nero model world (z up, robot faces -x)",
            "yaw_deg": math.degrees(self.yaw_rad),
            "mount_offset_m": [float(v) for v in self.t_th],
            "neutral_quat_xyzw": [float(v) for v in matrix_to_quat(self.r_tn)],
            "translation_scale": float(self.translation_scale),
            "quality": self.quality,
            **({"forearm": self.forearm} if self.forearm else {}),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TrackerCalibration":
        if int(d.get("version", 0)) != 1:
            raise CalibrationError(f"unsupported tracker calibration version {d.get('version')}")
        return cls(
            serial=str(d.get("serial", "")),
            yaw_rad=math.radians(float(d["yaw_deg"])),
            t_th=np.array(d.get("mount_offset_m", [0.0, 0.0, 0.0]), dtype=np.float64),
            r_tn=quat_to_matrix(np.array(d.get("neutral_quat_xyzw", [0, 0, 0, 1]), dtype=np.float64)),
            translation_scale=float(d.get("translation_scale", 1.0)),
            mount=str(d.get("mount", "")),
            created=str(d.get("created", "")),
            quality=dict(d.get("quality", {})),
            forearm=dict(d["forearm"]) if d.get("forearm") else None,
        )

    def save(self, path: str | Path = DEFAULT_CONFIG) -> Path:
        import yaml

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CONFIG) -> "TrackerCalibration":
        import yaml

        path = Path(path)
        if not path.exists():
            raise CalibrationError(f"no tracker calibration at {path}; run python -m tracker.calibrate first")
        return cls.from_dict(yaml.safe_load(path.read_text()))
