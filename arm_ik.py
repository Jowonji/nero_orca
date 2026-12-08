"""Relative wrist-image teleop → Nero 7-DoF damped-least-squares IK.

MediaPipe world landmarks are wrist-relative, so they cannot move the arm in
space. The publisher appends image-space wrist (x, y) and palm width; the first
valid sample is the origin, later samples are a delta around the anchor EE pose.
Orientation is held at the rest end-effector rotation (no camera-to-base calib).

With an Orbbec RGB-D camera the wrist position also carries the palm point
(X, Y, Z) in meters in the color camera frame. Then the delta is metric
(METRIC_SCALE m of EE per m of hand) instead of image-gain based; samples with
missing depth are dropped rather than mixed with the image cue.

Smoothing / robustness:
- One Euro filter on the image cue (low lag on fast moves, heavy smoothing at rest).
- x is scaled by the image aspect so left/right and up/down have the same gain.
- image mode: depth uses origin_palm / palm - 1 (distance ∝ 1 / apparent size).
- EE target speed is capped so a tracking glitch cannot yank the arm.
- nullspace term pulls the redundant DoF toward rest so the elbow stops wandering.
- stale wrist position (hand lost) holds the current pose; re-detection re-anchors without a jump.

Robot-frame input (``WristPositionMirror.update_robot_pose``, e.g. the calibrated VIVE tracker):
the sample is already the wrist point and orientation in the Nero base frame, so ``_cam_to_robot``,
the mirror sign and ``metric_scale`` are *not* applied; only ``robot_frame_scale`` (default 1.0),
the same metric filter, clamps, speed limits and IK. It re-anchors whenever the source's validity
epoch changes or the source invalidates (``invalidate``), however short the gap, and then holds for
``robot_frame_hold_s`` while re-anchoring to every sample (the tracker settles a few mm after
recovering), so a relocalisation jump never reaches the arm.

Position-first (tracker Pick & Place, see ``position_first_options``): the 6-DoF solver with the
hand held at a task home orientation (``HAND_HOMES``; rotation gain 0 by default, ``RotationShaping``
can let chosen axes through), a workspace box inside that orientation's reach and a reach guard that
stops the target at the reachable edge instead of trading position for orientation. ``recenter`` /
``set_clutch`` re-anchor the input without moving the arm; ``start_home`` drives the arm back to the
home pose in joint space at ``HOME_JOINT_SPEED``.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from limits import JOINTS, REST_QPOS

EE_BODY = "orca_right_R-Carpals_8d1f1041"
ORCA_WRIST_JOINT = "orca_right_wrist"
# IK target frames. "carpals": EE_BODY, after the Orca wrist (camera/glove modes, unchanged).
# "wrist_axis": the Orca wrist joint's anchor on the wrist axis, with the orientation of the body
# that carries the joint (fixed to the flange), so the Orca wrist angle never moves the target.
IK_TARGETS = ("carpals", "wrist_axis")
# Image +x (right) → robot +Y; image +y (down) → robot -Z; hand farther → robot +X.
IMAGE_ASPECT = 640.0 / 480.0
LATERAL_GAIN = 0.40  # m per image height
VERTICAL_GAIN = 0.40  # m per image height
DEPTH_GAIN = 0.25  # m per relative distance change (0.5 = hand 50% farther)
# Robot X, Y, Z (m) around rest. ±25/30/25 cm: worst model gravity load 76% (joint 2);
# only the far, raised corners are out of reach (IK stops at the closest pose).
POS_CLAMP = np.array([0.25, 0.30, 0.25], dtype=np.float64)
MAX_EE_SPEED = 0.8  # m/s

# Pick-and-place mode (--pick-place): J3/J5/J6 locked at 0 so J2, J4, J7 share one axis,
# and J7 = PICK_PITCH - J2 - J4 keeps the hand at one tilt (flange level by default). J1, J2, J4
# set the hand position: a 3-DoF action that is easier to learn. Fixed tilt shrinks the reach,
# so the home sits mid-workspace in front of the robot instead of at REST_QPOS. (A flat palm,
# by the arm or by the Orca wrist, and a +30 deg Orca wrist were tried and not kept.)
PICK_LOCKED = (2, 4, 5)  # J3, J5, J6 indices
PICK_PITCH = math.radians(90.0)  # flange (J7 -> Orca wrist) level; 135 was fingers ~45 deg down
PICK_ORCA_WRIST_DEG = 0.0  # Orca wrist at the anchor; the teleop adds the hand's tilt to it
# Orca wrist teleop: the operator's hand tilt (wrist->middle-MCP pitch in the camera frame),
# relative to the moment the hand was (re)acquired, moves the Orca wrist; positive = fingers
# down. Tilting down lowers the hand (worst-case drop below the IK reference: 11.9 cm at 0,
# 12.9 at +10, 13.9 at +20, 14.2 at +25 deg), so the floor rises by the extra drop.
PICK_WRIST_RANGE = (-40.0, 25.0)  # deg, teleop wrist command
PICK_WRIST_SCALE = 1.0
PICK_WRIST_MAX_SPEED = 120.0  # deg/s
PICK_WRIST_FLOOR_RISE = ((0.0, 0.0), (10.0, 0.010), (20.0, 0.020), (25.0, 0.023))  # (deg, m)
PICK_HOME_EE = np.array([-0.52, 0.0, 0.23], dtype=np.float64)  # m; robot faces -X
# Box around home (m). Table = robot base plane; at this tilt the hand reaches 9.8 cm below
# the EE body with open fingers and 11.9 cm with curled ones, so z >= 0.14 keeps it >= 2 cm
# above the table.
PICK_CLAMP_LO = np.array([-0.10, -0.25, -0.09], dtype=np.float64)
PICK_CLAMP_HI = np.array([0.10, 0.25, 0.30], dtype=np.float64)
# The box's far corners are beyond reach, and aiming there let the closest pose sag the hand
# toward the table. So the target's horizontal distance from the base is capped too, 1.5 cm
# inside the reachable edge, which shrinks with height (elbow >= 15 deg). The edge depends on
# the held tilt, so the tables are keyed by PICK_PITCH in degrees (nearest key is used):
#   90 (level flange, 2026-11-17 sweep): r_max 76 cm at EE z 14 cm .. 47 cm at 64 cm, reach
#       starts at 47 cm low down and 30 cm from z 39 cm; the box top (+30 cm, z 53 cm) still
#       has 59 cm of reach at the home radius 52 cm.
#   135 (fingers ~45 deg down): r_max 69.2 cm at z 14 cm, 60.4 cm at 34 cm; reach from 38 cm.
# "z_hi" is the box ceiling (m above home) the table covers; PICK_CLAMP_HI[2] is cut to it.
PICK_REACH: dict[int, dict] = {
    90: {
        "max": ((0.14, 0.745), (0.24, 0.735), (0.34, 0.705), (0.44, 0.655), (0.54, 0.575), (0.64, 0.455)),
        "min": ((0.14, 0.485), (0.24, 0.465), (0.34, 0.395), (0.39, 0.325), (0.44, 0.315)),
        "z_hi": 0.30,
    },
    135: {
        "max": ((0.14, 0.675), (0.34, 0.59)),
        "min": ((0.14, 0.40), (0.34, 0.40)),
        "z_hi": 0.11,
    },
}
# Slower target so the recorded action is one the arm actually follows (at 0.8 m/s joint 2
# lagged up to 41 deg and tripped the tracking-error hold).
PICK_MAX_EE_SPEED = 0.3  # m/s
# Elbow stays bent: past the reach boundary the IK otherwise straightens J4 through 0 and
# flips to the elbow-inverted branch (seen on the real arm: J4 -24 deg, J7 pinned at 89).
PICK_J4_MIN = math.radians(15.0)
# Joint speed cap on the command itself, so the recorded action never jumps (leaving the J4
# floor at the reach edge jumped J4 17 deg in one tick) and stays one the arm can follow: at
# 0.6 rad/s with --nero-speed 10 the real J1 managed ~17 deg/s and tripped the 20 deg
# tracking hold 5 times in 36 s. Below hardware.NERO_MAX_JOINT_SPEED (0.6) on purpose.
PICK_MAX_JOINT_SPEED = 0.4  # rad/s; run the arm at --nero-speed 20
WRIST_TIMEOUT = 0.5  # s without a new MediaPipe sample → hold and re-anchor later
# Robot-frame (tracker) input: hold after every (re)anchor. P1: the tracker settled 3.9-4.6 mm
# (max 6 mm) within the first second after recovering from occlusion / power cycle.
ROBOT_FRAME_HOLD_S = 1.0
ROBOT_FRAME_SCALE = 1.0  # m of EE per m of wrist; the tracker is metric and already in base axes
MIN_PALM_WIDTH = 0.02

# RGB-D mode: camera frame x right, y down, z away from the camera.
METRIC_SCALE = 1.5  # m of EE motion per m of hand motion (1.0 felt too narrow)

# One Euro filter per channel: x, y, palm width. Palm width is the noisiest.
FILTER_MIN_CUTOFF = np.array([1.2, 1.2, 0.6], dtype=np.float64)  # Hz
FILTER_BETA = np.array([8.0, 8.0, 4.0], dtype=np.float64)
FILTER_D_CUTOFF = 1.0
# RGB-D channels: X, Y, Z (m). Stereo depth Z is noisier than the lateral axes.
METRIC_FILTER_MIN_CUTOFF = np.array([1.2, 1.2, 0.8], dtype=np.float64)  # Hz
METRIC_FILTER_BETA = np.array([15.0, 15.0, 10.0], dtype=np.float64)

# 6-DoF mode (track_orientation): the EE follows the hand's orientation change as well.
ORIENT_WEIGHT = 0.2  # m per rad: how hard orientation error pulls vs position error in the IK
ORIENT_MAX_SPEED = math.radians(180.0)  # rad/s of EE rotation
ORIENT_FILTER_MIN_CUTOFF = np.array([1.5, 1.5, 1.5], dtype=np.float64)  # Hz, rotvec channels
ORIENT_FILTER_BETA = np.array([10.0, 10.0, 10.0], dtype=np.float64)

# Rotation shaping (6-DoF modes): the input rotation since the anchor, split along the hand's own
# axes at the anchor (roll = pointing direction, pitch = lateral, yaw = the third; defined on the
# level home and carried with the hand), masked, soft-deadbanded on its magnitude, then scaled.
# Masking works on the rotation-vector components (exact for one axis or small rotations).
ROTATION_AXES = ("roll", "pitch", "yaw")


@dataclass(frozen=True)
class RotationShaping:
    gain: float = 1.0  # 0 holds the anchor orientation
    axes: tuple[str, ...] = ROTATION_AXES
    deadband_deg: float = 0.0  # soft: the first deadband_deg of rotation are dropped, no step
    max_speed_deg: float | None = None  # EE rotation rate limit (deg/s); None = ORIENT_MAX_SPEED

    def __post_init__(self) -> None:
        if not (math.isfinite(self.gain) and self.gain >= 0.0):
            raise ValueError(f"rotation gain must be >= 0, got {self.gain}")
        bad = [a for a in self.axes if a not in ROTATION_AXES]
        if bad or len(set(self.axes)) != len(self.axes):
            raise ValueError(f"rotation axes must be distinct names from {ROTATION_AXES}, got {self.axes}")
        if not (math.isfinite(self.deadband_deg) and self.deadband_deg >= 0.0):
            raise ValueError(f"rotation deadband must be >= 0 deg, got {self.deadband_deg}")
        if self.max_speed_deg is not None and not (math.isfinite(self.max_speed_deg) and self.max_speed_deg > 0.0):
            raise ValueError(f"rotation max speed must be > 0 deg/s, got {self.max_speed_deg}")

    @property
    def passthrough(self) -> bool:
        """The input rotation reaches the goal unchanged (the original 6-DoF behaviour)."""
        return self.gain == 1.0 and set(self.axes) == set(ROTATION_AXES) and self.deadband_deg == 0.0

    @property
    def max_speed_rad(self) -> float:
        return ORIENT_MAX_SPEED if self.max_speed_deg is None else math.radians(self.max_speed_deg)


@dataclass(frozen=True)
class HandHome:
    """Task home orientation for position-first: the home pose has J3 = J5 = J6 = 0 and
    J2 + J4 + J7 = ``pitch_deg`` (as PICK_PITCH: 90 = flange level, hand forward), with the IK
    target at PICK_HOME_EE. ``workspace_lo/hi`` (m, around the home wrist-axis point) are chosen
    inside the reach that keeps this orientation, above the table (robot base plane, z = 0) with
    the hand's lowest point >= 2 cm over it at any Orca wrist angle and finger pose."""

    name: str
    pitch_deg: float
    workspace_lo: tuple[float, float, float]
    workspace_hi: tuple[float, float, float]
    validated: bool  # measured in MuJoCo teleop (M1b onwards); False = offline reach check only


# Level (2026-12-04, M1 replay + reach grid, wrist_axis target at (-0.52, 0, 0.23)):
#   fixed-orientation reach (pos < 1 cm, palm < 3 deg) covers x -10..+10, y +-25 cm for z -25..+15;
#   the forward-top corner (x -10, z +20) is partly out (the reach guard stops there). The hand
#   hangs up to 12.3 cm below the wrist axis (open fingers, Orca wrist +35), so z >= -9 cm.
# Fingers 45 deg down (pitch 135, offline reach grid only): fixed-orientation reach covers x -5..+10,
#   y +-25 cm for z -10..+5 and narrows forward above that; the hand hangs up to 18.2 cm below the
#   wrist axis, so z >= -3 cm. Not yet used in MuJoCo teleop.
# 2026-12-04 (MVP): the z floors now come from the live TableGuard, not from a worst-case hand pose
# (M1b: the old -9 cm level floor kept the fingertips 13 cm over the table). Reach study with the
# table guard: level fingertips stop 5.2 cm up (the thumb touches first); 45 deg down reaches
# 1.7 cm at fingertip radius 0.47-0.76 m, 30 deg down 2.5 cm at 0.49-0.79 m.
# Default down30 (p2_mvp_pick_03): down45 plus sim sag (arm +3 deg, Orca wrist +4 deg) put the hand
# ~51 deg down and felt pitched forward. Replaying that run, down30 reaches the table as well
# (fingers to -0.5 cm, reach-limited 3.7 % vs 7.3 %), the hand sits 28 deg down at home and a
# multi-finger grasp lifts and places the cube; a thumb-index pinch only works with down45.
HAND_HOMES: dict[str, HandHome] = {
    "level": HandHome("level", 90.0, (-0.10, -0.25, -0.25), (0.10, 0.25, 0.20), validated=False),
    "down30": HandHome("down30", 120.0, (-0.12, -0.25, -0.25), (0.15, 0.25, 0.10), validated=False),
    "down45": HandHome("down45", 135.0, (-0.12, -0.25, -0.25), (0.15, 0.25, 0.10), validated=False),
}

@dataclass(frozen=True)
class TableGuard:
    """Arm steps may not bring the robot below a table plane (reach guard condition). Finger
    segments (proximal + distal) may touch it, so grasping on the table works by contact; the arm
    links, the hand structure and the palm keep ``clearance``. The live Orca joint state (glove
    wrist and fingers) is used, so curled fingers or a raised wrist let the arm go lower. A pose
    already below the line may still move as long as it does not go lower (the hand's own motion
    can put fingers there). Sim contact policy: hardware needs its own (stricter) review."""

    z: float = 0.0  # m, table top in the base frame (robot base plane)
    clearance: float = 0.01  # arm links, palm, hand structure
    finger_clearance: float = -0.005  # finger segments: touching allowed, pressing in is not


# Body-name parts treated as finger segments by the table guard (Orca v2 model).
FINGER_BODY_TAGS = ("-PP_", "FingerTip", "T-DP_")


def position_first_options(home: str = "down30", rotation: RotationShaping | None = None,
                           workspace: tuple | None = None, table: TableGuard | None = None) -> dict:
    """NeroArmIK keyword arguments for position-first (use with ik_target="wrist_axis")."""
    if home not in HAND_HOMES:
        raise ValueError(f"hand home must be one of {sorted(HAND_HOMES)}, got {home!r}")
    preset = HAND_HOMES[home]
    return {
        "track_orientation": True,
        "pick_pitch_deg": preset.pitch_deg,
        "rotation": rotation if rotation is not None else RotationShaping(gain=0.0),
        "workspace": workspace if workspace is not None else (preset.workspace_lo, preset.workspace_hi),
        "reach_guard": True,
        "table": table if table is not None else TableGuard(),
        "max_ee_speed": POSITION_FIRST_MAX_EE_SPEED,
        "max_joint_speed": POSITION_FIRST_MAX_JOINT_SPEED,
    }


# Reach guard: a target the IK cannot meet within these tolerances is pulled back along the step
# (bisection) to the farthest one it can, so an unreachable goal stops the arm at the edge.
REACH_POS_TOL = 0.005  # m
REACH_ROT_TOL = math.radians(2.0)
REACH_BISECT_STEPS = 5
# ... and a target that would take a joint closer than this to its (sim) limit, unless the joint is
# already there and not moving closer, also counts as out of reach (keeps headroom at the box faces:
# J6 sits on its -41 deg limit at the y +25, x +10, z +20 corner otherwise).
REACH_JOINT_MARGIN = math.radians(5.0)
POSITION_FIRST_MAX_EE_SPEED = 0.5  # m/s
# rad/s per joint on the command, enforced inside the reach guard (the target advances only as far
# as the joints can follow this tick, so the command never lags its target). Holding the hand's
# orientation while J1 swings needs the wrist joints to counter-rotate: at 1.0 a 0.25 m/s in-box
# sweep was slowed 17% of the time (lag p95 3.4 cm), at 1.5 3.6% (1.4 cm). Sim value: the real
# Nero is capped at 0.6 (hardware.NERO_MAX_JOINT_SPEED), so this needs revisiting before hardware.
POSITION_FIRST_MAX_JOINT_SPEED = 1.5
HOME_JOINT_SPEED = 0.5  # rad/s, start_home's joint-space return

DAMPING = 1.5e-3
STEP_CLIP = 0.12
IK_ITERS = 10
NULLSPACE_GAIN = 0.05  # per IK iteration, toward REST_QPOS


def _reach_tables(pick_pitch_rad: float) -> dict:
    deg = math.degrees(pick_pitch_rad)
    key = min(PICK_REACH, key=lambda k: abs(k - deg))
    if abs(key - deg) > 10.0:
        import logging

        logging.getLogger(__name__).warning(
            "no reach table for pick pitch %.0f deg; using the %d deg one", deg, key
        )
    return PICK_REACH[key]


def _clamp_radius(goal: np.ndarray, tables: dict) -> np.ndarray:
    """Pull a pick-mode target inside the reachable horizontal radius for its height."""
    zs, rs = zip(*tables["max"], strict=True)
    r_max = float(np.interp(goal[2], zs, rs))
    zs, rs = zip(*tables["min"], strict=True)
    r_min = float(np.interp(goal[2], zs, rs))
    r = float(np.hypot(goal[0], goal[1]))
    r_clamped = float(np.clip(r, r_min, r_max))
    if r == r_clamped or r == 0.0:
        return goal
    out = goal.copy()
    out[:2] *= r_clamped / r
    return out


def _hand_pitch(keypoints: object) -> float | None:
    """Wrist->middle-MCP angle below the camera's horizontal plane (rad, down positive).

    MediaPipe world landmarks are metric and camera-oriented (x right, y down)."""
    if keypoints is None:
        return None
    kp = np.asarray(keypoints, dtype=np.float64).reshape(-1, 3)
    if kp.shape[0] < 10:
        return None
    d = kp[9] - kp[0]
    if not np.all(np.isfinite(d)) or float(np.linalg.norm(d)) < 1e-6:
        return None
    return float(math.atan2(d[1], math.hypot(d[0], d[2])))


@dataclass
class WristPosition:
    """Image-space wrist cue: x, y in [0, 1], palm_width in [0, 1]; optional metric palm."""

    wrist_image: np.ndarray  # (3,)
    stamp: float = field(default_factory=time.perf_counter)
    palm_xyz: np.ndarray | None = None  # (3,) camera frame, meters
    hand_pitch: float | None = None  # rad, wrist->middle MCP below the camera's horizontal
    hand_rot: np.ndarray | None = None  # (3, 3) hand orientation, camera convention; used relatively
    frame: str = "camera"  # "camera" (x right, y down, z away) or "robot" (Nero base, already mapped)
    epoch: tuple | None = None  # (source validity epoch, mirror invalidation count); a change re-anchors

    @property
    def metric(self) -> bool:
        return self.palm_xyz is not None

    @property
    def cue(self) -> np.ndarray:
        return self.wrist_image if self.palm_xyz is None else self.palm_xyz


class OneEuroFilter:
    """Vector One Euro filter (Casiez et al. 2012) driven by wall-clock dt."""

    def __init__(self, min_cutoff: np.ndarray, beta: np.ndarray, d_cutoff: float) -> None:
        self._min_cutoff = np.asarray(min_cutoff, dtype=np.float64)
        self._beta = np.asarray(beta, dtype=np.float64)
        self._d_cutoff = float(d_cutoff)
        self._x: np.ndarray | None = None
        self._dx = np.zeros_like(self._min_cutoff)

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray:
        tau = 1.0 / (2.0 * math.pi * np.asarray(cutoff, dtype=np.float64))
        return 1.0 / (1.0 + tau / dt)

    def reset(self, x: np.ndarray | None = None) -> None:
        self._x = None if x is None else np.array(x, dtype=np.float64)
        self._dx = np.zeros_like(self._min_cutoff)

    def __call__(self, x: np.ndarray, dt: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x is None or dt <= 0.0:
            if self._x is None:
                self._x = x.copy()
            return self._x.copy()
        dx = (x - self._x) / dt
        a_d = self._alpha(self._d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self._min_cutoff + self._beta * np.abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        return self._x.copy()


class WristPositionMirror:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: WristPosition | None = None
        self._invalidations = 0  # part of the robot-frame epoch: a gap shorter than a tick still re-anchors

    def update_from_landmarks(self, landmarks: object) -> None:
        wrist = getattr(landmarks, "wrist_position", None)
        if wrist is None:
            return
        arr = np.asarray(wrist, dtype=np.float64).reshape(-1)
        if arr.shape[0] < 3 or not np.all(np.isfinite(arr[:3])):
            return
        if arr[2] < MIN_PALM_WIDTH:
            return
        palm_xyz = None
        if arr.shape[0] >= 6:
            if not np.all(np.isfinite(arr[3:6])):
                return  # RGB-D publisher without depth on the palm: hold, don't mix cues
            palm_xyz = arr[3:6].copy()
        with self._lock:
            self._latest = WristPosition(
                wrist_image=arr[:3].copy(),
                stamp=time.perf_counter(),
                palm_xyz=palm_xyz,
                hand_pitch=_hand_pitch(getattr(landmarks, "keypoints", None)),
            )

    def update_hand_pitch(self, pitch: float) -> None:
        """Hand tilt only (rad, down positive), e.g. from a glove IMU: the arm holds its
        anchor (the cue never moves from HOLD_CUE) while pick mode follows the tilt."""
        if not math.isfinite(pitch):
            return
        with self._lock:
            self._latest = WristPosition(
                wrist_image=HOLD_CUE.copy(), stamp=time.perf_counter(), hand_pitch=float(pitch)
            )

    def update_metric(
        self,
        palm_xyz: np.ndarray,
        hand_pitch: float | None = None,
        hand_rot: np.ndarray | None = None,
    ) -> None:
        """Metric wrist position (m) in the camera convention (x right, y down, z away), e.g.
        a glove's estimated wrist converted to that frame; goes down the RGB-D path.
        ``hand_rot`` (3x3, same convention) lets the 6-DoF arm mode follow the orientation."""
        xyz = np.asarray(palm_xyz, dtype=np.float64).reshape(-1)
        if xyz.shape[0] != 3 or not np.all(np.isfinite(xyz)):
            return
        pitch = None if hand_pitch is None or not math.isfinite(hand_pitch) else float(hand_pitch)
        rot = None
        if hand_rot is not None:
            rot = np.asarray(hand_rot, dtype=np.float64)
            if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
                rot = None
        with self._lock:
            self._latest = WristPosition(
                wrist_image=HOLD_CUE.copy(),
                stamp=time.perf_counter(),
                palm_xyz=xyz.copy(),
                hand_pitch=pitch,
                hand_rot=rot,
            )

    def update_robot_pose(self, xyz_base: np.ndarray, rot_base: np.ndarray | None, epoch: int) -> None:
        """Wrist point (m) and orientation (3x3) already in the Nero base frame, e.g. a calibrated
        tracker. ``epoch`` is the source's validity epoch: a new value re-anchors the arm."""
        xyz = np.asarray(xyz_base, dtype=np.float64).reshape(-1)
        if xyz.shape[0] != 3 or not np.all(np.isfinite(xyz)):
            self.invalidate()
            return
        rot = None
        if rot_base is not None:
            rot = np.asarray(rot_base, dtype=np.float64)
            if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
                self.invalidate()
                return
        with self._lock:
            self._latest = WristPosition(
                wrist_image=HOLD_CUE.copy(),
                stamp=time.perf_counter(),
                palm_xyz=xyz.copy(),
                hand_rot=None if rot is None else rot.copy(),
                frame="robot",
                epoch=(int(epoch), self._invalidations),
            )

    def invalidate(self) -> None:
        """The source has no valid sample (tracking lost, rotation only, stale): the arm holds
        and re-anchors on the next valid sample, regardless of how long the gap was."""
        with self._lock:
            self._latest = None
            self._invalidations += 1

    def snapshot(self) -> WristPosition | None:
        with self._lock:
            return self._latest

    def reset(self) -> None:
        with self._lock:
            self._latest = None


# A fixed image cue: anchoring on it and feeding it back gives a zero arm offset.
HOLD_CUE = np.array([0.5, 0.5, 0.12], dtype=np.float64)


class NeroArmIK:
    def __init__(
        self,
        model,
        mirror_lateral: bool = False,
        pick_place: bool = False,
        pick_pitch_deg: float | None = None,
        track_orientation: bool = False,
        ik_target: str = "carpals",
        rotation: RotationShaping | None = None,
        workspace: tuple[np.ndarray, np.ndarray] | None = None,
        reach_guard: bool = False,
        table: TableGuard | None = None,
        max_ee_speed: float | None = None,
        max_joint_speed: float | None = None,
    ) -> None:
        """``mirror_lateral``: the camera faces the operator (a mirror view), so the
        operator's right is the image's left; flip robot Y so right still means right.
        ``pick_place``: locked-wrist 3-DoF mode around ``PICK_HOME_EE`` (see PICK_*).
        ``pick_pitch_deg``: J2+J4+J7 held in pick mode (default PICK_PITCH 90 = flange
        level, hand pointing forward; 135 = fingers ~45 deg down for top-down table grasps).
        ``track_orientation``: 6-DoF mode (not with pick_place): all seven joints follow the
        hand's position *and* orientation change (``WristPosition.hand_rot``), starting from
        the level-flange home; the spare DoF settles toward that home (elbow down).
        ``ik_target``: ``"carpals"`` (default) or ``"wrist_axis"`` (see IK_TARGETS; tracker mode,
        where the Orca wrist is driven separately and must not feed back into the arm).
        ``rotation``: how the input rotation reaches the 6-DoF goal (default: unchanged).
        ``workspace``: (lo, hi) target box around the home (m), replacing POS_CLAMP.
        ``reach_guard``: 6-DoF only; stop the target where the IK can still meet it.
        ``max_ee_speed`` (m/s) / ``max_joint_speed`` (rad/s): overrides / an extra command cap.
        Position-first bundles these: ``position_first_options``."""
        import mujoco

        if pick_place and track_orientation:
            raise ValueError("track_orientation is the free 6-DoF mode; not with pick_place")
        if ik_target not in IK_TARGETS:
            raise ValueError(f"ik_target must be one of {IK_TARGETS}, got {ik_target!r}")
        if pick_place and ik_target != "carpals":
            raise ValueError("pick_place evaluates the hand at a pinned Orca wrist: carpals target only")
        if rotation is not None and not rotation.passthrough and not track_orientation:
            raise ValueError("rotation shaping needs the 6-DoF solver (track_orientation)")
        if reach_guard and not track_orientation:
            raise ValueError("reach_guard checks the 6-DoF solution (track_orientation)")
        if table is not None and not reach_guard:
            raise ValueError("the table guard is a reach_guard condition")
        if pick_place and (workspace is not None or max_ee_speed is not None or max_joint_speed is not None):
            raise ValueError("pick_place has its own box and speed limits")
        self._model = model
        self._pick_pitch = PICK_PITCH if pick_pitch_deg is None else math.radians(pick_pitch_deg)
        self._reach = _reach_tables(self._pick_pitch) if pick_place else None  # pick-mode radius tables
        self._lateral_sign = -1.0 if mirror_lateral else 1.0
        self._orient = bool(track_orientation)
        # Camera convention (x right, y down, z away) -> robot (X back, Y, Z up); det may be -1
        # (the mirror), which is fine for conjugating rotation deltas.
        self._cam_to_robot = np.array(
            [[0.0, 0.0, 1.0], [self._lateral_sign, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64
        )
        self._ee = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY)
        if self._ee < 0:
            raise RuntimeError(f"IK end-effector body missing: {EE_BODY}")
        # EE_BODY sits after the Orca wrist, so the wrist angle moves it (2.6 cm at +30 deg).
        # Pick mode evaluates the hand at PICK_ORCA_WRIST_DEG regardless of the sink's state.
        wrist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, ORCA_WRIST_JOINT)
        self._wrist_adr = int(model.jnt_qposadr[wrist]) if wrist >= 0 else None
        self.ik_target = ik_target
        self._ee_point: np.ndarray | None = None  # target point in the EE body frame (None = origin)
        if ik_target == "wrist_axis":
            if wrist < 0 or int(model.jnt_bodyid[wrist]) != self._ee:
                raise RuntimeError(f"{ORCA_WRIST_JOINT} must belong to {EE_BODY}")
            # The joint's body (Carpals) is attached to its parent by a fixed pos/quat; the joint
            # anchor expressed in the parent frame is therefore constant for every wrist angle.
            parent = int(model.body_parentid[self._ee])
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, model.body_quat[self._ee])
            self._ee_point = np.array(model.body_pos[self._ee], dtype=np.float64) + rot.reshape(3, 3) @ np.array(
                model.jnt_pos[wrist], dtype=np.float64
            )
            self._ee = parent
        self._lo = np.array([spec["sim_lower"] for spec in JOINTS], dtype=np.float64)
        self._hi = np.array([spec["sim_upper"] for spec in JOINTS], dtype=np.float64)
        self._pick = bool(pick_place)
        self._clamp_lo = PICK_CLAMP_LO if self._pick else -POS_CLAMP
        self._clamp_hi = PICK_CLAMP_HI.copy() if self._pick else POS_CLAMP
        if self._pick:
            self._clamp_hi[2] = min(self._clamp_hi[2], float(self._reach["z_hi"]))
        self._max_ee_speed = PICK_MAX_EE_SPEED if self._pick else MAX_EE_SPEED
        if workspace is not None:
            lo, hi = (np.array(v, dtype=np.float64).reshape(3) for v in workspace)
            if not (np.all(lo <= 0.0) and np.all(hi >= 0.0) and np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
                raise ValueError(f"workspace must contain the home: lo {lo}, hi {hi}")
            self._clamp_lo, self._clamp_hi = lo, hi
        if max_ee_speed is not None:
            self._max_ee_speed = float(max_ee_speed)
        self._max_joint_speed = None if max_joint_speed is None else float(max_joint_speed)
        self._rotation = rotation if rotation is not None else RotationShaping()
        self._reach_guard = bool(reach_guard)
        self._hand_axes_local = np.eye(3)
        if self._orient and not self._rotation.passthrough:
            self._hand_axes_local = self._level_hand_axes()
        if self._pick or self._orient:
            self._rest_q = self._pick_home_q()  # level flange in front of the robot
        else:
            self._rest_q = np.array(REST_QPOS, dtype=np.float64)
        self._fk_data = mujoco.MjData(model)
        self._table = table
        self._table_now = (math.inf, math.inf)
        self._table_offset = (0.0, 0.0)
        # Commanded Orca joints (qpos address -> rad, ``set_table_hand``): when set, each arm step is
        # also checked with this hand pose (the command ghost), not only with the hand in ``data``.
        self._table_hand: dict[int, float] | None = None
        self._table_now_cmd = (math.inf, math.inf)
        # Home moves are checked tick by tick against the table too (opt-in, set by the sink's
        # command-hand guard): a step that would go lower under a line cancels the home move.
        self.home_table_guard = False
        self.home_table_cancels = 0
        if table is not None:
            self._table_geoms = self._table_geom_sets()
        self.reach_limited = False  # the last solve pulled the target back to the reachable edge
        self._clutch_open = False
        self._homing = False
        self._q = self._rest_q.copy()
        self._image_filter = OneEuroFilter(FILTER_MIN_CUTOFF, FILTER_BETA, FILTER_D_CUTOFF)
        self._metric_filter = OneEuroFilter(
            METRIC_FILTER_MIN_CUTOFF, METRIC_FILTER_BETA, FILTER_D_CUTOFF
        )
        self._filter = self._image_filter
        self._metric = False
        self._rest_ee = np.zeros(3, dtype=np.float64)
        self._anchor_ee = np.zeros(3, dtype=np.float64)
        self._target = np.zeros(3, dtype=np.float64)
        self._origin: np.ndarray | None = None
        self._last_solve: float | None = None
        self._pitch_filter = OneEuroFilter(np.array([1.0]), np.array([4.0]), FILTER_D_CUTOFF)
        self._pitch_zero: float | None = None
        self._wrist_teleop = 0.0  # deg, added to PICK_ORCA_WRIST_DEG
        self.metric_scale = METRIC_SCALE  # m of EE per m of metric input; inputs may override
        self._rest_rot = np.eye(3)
        self._anchor_rot = np.eye(3)
        self._rot_target = np.eye(3)
        self._rot_accepted = np.eye(3)  # reach guard: the rotation of the last accepted target
        self.rotation_input = np.zeros(3)  # last input rotation since the anchor (base rotvec, before shaping)
        self._rot_origin: np.ndarray | None = None
        self._rot_filter = OneEuroFilter(ORIENT_FILTER_MIN_CUTOFF, ORIENT_FILTER_BETA, FILTER_D_CUTOFF)
        self.robot_frame_scale = ROBOT_FRAME_SCALE
        self.robot_frame_hold_s = ROBOT_FRAME_HOLD_S
        self._frame = "camera"
        self._epoch: int | None = None
        self._hold_until = 0.0

    @property
    def home_q(self) -> np.ndarray:
        """Arm pose the teleop starts from: REST_QPOS, or the pick-and-place home."""
        return self._rest_q.copy()

    def _pin_wrist(self, data) -> float | None:
        """Pick mode: set the Orca wrist to PICK_ORCA_WRIST_DEG; return the previous value."""
        if not self._pick or self._wrist_adr is None:
            return None
        previous = float(data.qpos[self._wrist_adr])
        data.qpos[self._wrist_adr] = math.radians(PICK_ORCA_WRIST_DEG)
        return previous

    def _pick_home_q(self) -> np.ndarray:
        import mujoco

        data = mujoco.MjData(self._model)
        self._pin_wrist(data)
        self._q = np.array(REST_QPOS, dtype=np.float64)
        self._q[1], self._q[3] = 0.5, 1.5  # elbow-up seed in front of the robot
        for _ in range(40):
            self._q = self._ik_pick(data, PICK_HOME_EE)
        data.qpos[:7] = self._q
        mujoco.mj_kinematics(self._model, data)
        miss = float(np.linalg.norm(PICK_HOME_EE - self._ee_pos(data)))
        if miss > 0.005:
            raise RuntimeError(f"pick-and-place home unreachable ({miss * 100:.1f} cm off)")
        return self._q.copy()

    def _level_hand_axes(self) -> np.ndarray:
        """Hand roll/pitch/yaw axes (columns) in the IK target frame, from the level home: roll =
        pointing (robot -X, the robot faces -X), pitch = robot +Y, yaw = robot +Z. Carried with the
        hand, so a tilted home (e.g. fingers down) tilts them too."""
        import mujoco

        saved = self._pick_pitch
        try:
            self._pick_pitch = math.radians(90.0)
            q = self._pick_home_q()
        finally:
            self._pick_pitch = saved
        data = mujoco.MjData(self._model)
        data.qpos[:7] = q
        mujoco.mj_kinematics(self._model, data)
        rot = np.array(data.xmat[self._ee], dtype=np.float64).reshape(3, 3)
        return rot.T @ np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).T

    def _table_geom_sets(self) -> tuple[list[int], list[int]]:
        """(protected geoms, finger geoms) under the arm's first moving link; parts that already sit
        below the clearance at home (the base) are left out."""
        import mujoco

        m = self._model
        root = int(m.jnt_bodyid[0])  # body of joint1
        def under(b: int) -> bool:
            while b > 0:
                if b == root:
                    return True
                b = int(m.body_parentid[b])
            return False
        protected, fingers = [], []
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if not under(b):
                continue
            name = m.body(b).name
            (fingers if any(tag in name for tag in FINGER_BODY_TAGS) else protected).append(g)
        d = mujoco.MjData(m)
        d.qpos[:7] = self._rest_q
        mujoco.mj_kinematics(m, d)
        keep = [g for g in protected if self._geom_low(d, [g]) >= self._table.z + self._table.clearance]
        return keep, fingers

    @staticmethod
    def _geom_low(data, geoms) -> float:
        """Lowest z of the geoms' bounding boxes (conservative for meshes)."""
        m = data.model
        low = math.inf
        for g in geoms:
            half, center = m.geom_aabb[g][3:], m.geom_aabb[g][:3]
            rot = np.asarray(data.geom_xmat[g]).reshape(3, 3)
            # lowest corner of an oriented box: centre z minus the |R row z| . half extents
            z = float(data.geom_xpos[g][2] + rot[2] @ center - np.abs(rot[2]) @ half)
            low = min(low, z)
        return low

    def _table_lows(self, fk) -> tuple[float, float]:
        protected, fingers = self._table_geoms
        return self._geom_low(fk, protected), self._geom_low(fk, fingers)

    def set_table_hand(self, hand: dict[int, float] | None) -> None:
        """Commanded Orca joints (qpos address -> rad, wrist included) for the table guard: each arm
        step must then also keep the clearance (or not go lower) with this hand, besides the hand
        state in ``data`` (real feedback / sim). ``None``: only the hand in ``data`` (default)."""
        self._table_hand = None if hand is None else {int(a): float(v) for a, v in hand.items()}

    def _table_lows_at(self, data, q: np.ndarray, hand: dict[int, float] | None) -> tuple[float, float]:
        """Table lows of ``data``'s state with the arm at ``q`` and the Orca joints in ``hand``."""
        import mujoco

        fk = self._fk_data
        fk.qpos[:] = data.qpos
        fk.qpos[:7] = q
        for adr, v in (hand or {}).items():
            fk.qpos[adr] = v
        mujoco.mj_kinematics(self._model, fk)
        return self._table_lows(fk)

    def _table_worse(self, lows: tuple[float, float], now: tuple[float, float]) -> bool:
        """The existing rule: below the clearance line and lower than now (protected / fingers)."""
        t = self._table
        return (lows[0] < t.z + t.clearance and lows[0] < now[0] - 1e-9) or (
            lows[1] < t.z + t.finger_clearance and lows[1] < now[1] - 1e-9)

    def table_hand_allows(self, data, q_follow: np.ndarray, q: np.ndarray,
                          hand_now: dict[int, float], hand_new: dict[int, float]) -> bool:
        """May the commanded hand change from ``hand_now`` to ``hand_new`` with the arm command ``q``?
        Not when it takes a protected part (wrist, palm, hand structure) below the clearance or the
        fingers below theirs, lower than ``hand_now`` has them (same rule as an arm step). The real
        arm's sag below the command it follows (``q_follow``, from the state in ``data``) shifts both
        down, as in ``_ik_guarded``. No table guard: always True."""
        if self._table is None:
            return True
        actual = self._table_lows_at(data, np.asarray(data.qpos[:7], dtype=np.float64), None)
        follow = self._table_lows_at(data, q_follow, None)
        off = (min(0.0, actual[0] - follow[0]), min(0.0, actual[1] - follow[1]))
        now = self._table_lows_at(data, q, hand_now)
        new = self._table_lows_at(data, q, hand_new)
        return not self._table_worse((new[0] + off[0], new[1] + off[1]), (now[0] + off[0], now[1] + off[1]))

    # ------------------------------------------------------------ recenter / clutch / home

    def recenter(self) -> None:
        """Keep the arm where it is and take the next input sample as the new reference (as after
        a tracking gap: robot-frame input then settle-holds for ``robot_frame_hold_s``)."""
        if self._origin is not None:
            self._origin = None
            self._anchor_ee = self._target.copy()
            self._anchor_rot = self._rot_target.copy()
            self._rot_origin = None

    def set_clutch(self, engaged: bool) -> None:
        """Disengaged: the arm holds and ignores the input; engaging again re-anchors (no jump)."""
        self._clutch_open = not engaged
        self.recenter()

    @property
    def clutch_engaged(self) -> bool:
        return not self._clutch_open

    def start_home(self) -> None:
        """Drive the arm back to ``home_q`` in joint space at HOME_JOINT_SPEED, input ignored; then
        the target is the home pose and the next sample re-anchors there."""
        self.recenter()
        self._homing = True

    @property
    def homing(self) -> bool:
        return self._homing

    def _home_step_violates(self, data, q_next: np.ndarray) -> bool:
        """The next home step would take a part lower under its line (existing rule), with the hand
        in ``data`` (real feedback / sim) or with the commanded hand (``set_table_hand``)."""
        actual = self._table_lows_at(data, np.asarray(data.qpos[:7], dtype=np.float64), None)
        cmd = self._table_lows_at(data, self._q, None)
        off = (min(0.0, actual[0] - cmd[0]), min(0.0, actual[1] - cmd[1]))
        shift = lambda lows: (lows[0] + off[0], lows[1] + off[1])  # noqa: E731
        if self._table_worse(shift(self._table_lows_at(data, q_next, None)), shift(cmd)):
            return True
        hand = self._table_hand
        return hand is not None and self._table_worse(shift(self._table_lows_at(data, q_next, hand)),
                                                      shift(self._table_lows_at(data, self._q, hand)))

    def _cancel_home(self) -> np.ndarray:
        """Stop the home move where the arm is: the target becomes this pose and the input
        re-anchors on its next sample (nothing held back is applied at once)."""
        import mujoco

        self._homing = False
        self.home_table_cancels += 1
        fk = self._fk_data
        fk.qpos[:7] = self._q
        mujoco.mj_kinematics(self._model, fk)
        pos, rot = self.ee_pose(fk)
        self._target, self._rot_target, self._rot_accepted = pos, rot, rot.copy()
        self._anchor_ee, self._anchor_rot = pos.copy(), rot.copy()
        self._origin = None
        self._rot_origin = None
        return self._q.copy()

    def _home_step(self, dt: float, data=None) -> np.ndarray:
        step = self._rest_q - self._q
        limit = HOME_JOINT_SPEED * dt
        biggest = float(np.max(np.abs(step)))
        if (self.home_table_guard and self._table is not None and data is not None and biggest >= 1e-9
                and limit > 0.0):
            q_next = self._rest_q if biggest <= limit else self._q + step * (limit / biggest)
            if self._home_step_violates(data, q_next):
                return self._cancel_home()
        if biggest <= limit or biggest < 1e-9:
            self._q = self._rest_q.copy()
            self._homing = False
            self._origin = None
            self._target = self._rest_ee.copy()
            self._anchor_ee = self._rest_ee.copy()
            self._rot_target = self._rest_rot.copy()
            self._rot_accepted = self._rest_rot.copy()
            self._anchor_rot = self._rest_rot.copy()
            self._rot_origin = None
        elif limit > 0.0:
            import mujoco

            self._q = self._q + step * (limit / biggest)
            # the target follows the returning arm, so it reads as met throughout (status, logs)
            self._fk_data.qpos[:7] = self._q
            mujoco.mj_kinematics(self._model, self._fk_data)
            pos, rot = self.ee_pose(self._fk_data)
            self._target, self._rot_target, self._rot_accepted = pos, rot, rot.copy()
        return self._q.copy()

    def capture_rest_ee(self, data) -> None:
        import mujoco

        data.qpos[:7] = self._rest_q
        self._pin_wrist(data)
        mujoco.mj_forward(self._model, data)
        self._rest_ee = self._ee_pos(data)
        self._anchor_ee = self._rest_ee.copy()
        self._target = self._rest_ee.copy()
        self._rest_rot = np.array(data.xmat[self._ee], dtype=np.float64).reshape(3, 3)
        self._anchor_rot = self._rest_rot.copy()
        self._rot_target = self._rest_rot.copy()
        self._rot_accepted = self._rest_rot.copy()
        self._rot_origin = None
        self._rot_filter.reset()
        self._q = self._rest_q.copy()
        self._origin = None
        self._image_filter.reset()
        self._metric_filter.reset()
        self._last_solve = None
        self._pitch_zero = None
        self._wrist_teleop = 0.0
        self._frame = "camera"
        self._epoch = None
        self._hold_until = 0.0
        self._homing = False
        self.reach_limited = False

    def adopt_pose(self, data, q: np.ndarray) -> None:
        """Take ``q`` (e.g. real joint feedback) as the current command without moving the arm: the
        target and orientation become its pose, the input re-anchors on the next sample. Used instead
        of a home move when the arm starts wherever it is (``tracker.real_follow``). The workspace box
        stays around the home (``capture_rest_ee``)."""
        import mujoco

        q = np.asarray(q, dtype=np.float64).reshape(7)
        if not np.all(np.isfinite(q)):
            raise ValueError(f"adopt_pose needs finite joint angles, got {q}")
        fk = self._fk_data
        fk.qpos[:] = data.qpos
        fk.qpos[:7] = q
        mujoco.mj_kinematics(self._model, fk)
        pos, rot = self.ee_pose(fk)
        self._q = q.copy()
        self._target, self._anchor_ee = pos.copy(), pos.copy()
        self._rot_target, self._rot_accepted, self._anchor_rot = rot.copy(), rot.copy(), rot.copy()
        self._origin = None
        self._rot_origin = None
        self._rot_filter.reset()
        self._image_filter.reset()
        self._metric_filter.reset()
        self._last_solve = None
        self._epoch = None
        self._hold_until = 0.0
        self._homing = False
        self.reach_limited = False
        self._table_now = (math.inf, math.inf)
        self._table_offset = (0.0, 0.0)
        self._table_now_cmd = (math.inf, math.inf)

    @property
    def holding(self) -> bool:
        """True while the arm is held: no anchor yet / input lost / clutch open / homing, or the
        post-anchor settle hold."""
        return self._homing or self._origin is None or time.perf_counter() < self._hold_until

    @property
    def wrist_deg(self) -> float:
        """Orca wrist command (deg): pick mode adds the teleop tilt; otherwise 0."""
        return PICK_ORCA_WRIST_DEG + self._wrist_teleop if self._pick else 0.0

    def _update_wrist(self, pitch: float | None, dt: float) -> None:
        """Pick mode: follow the operator's hand tilt relative to the anchor."""
        if not self._pick or pitch is None or self._pitch_zero is None:
            return
        filtered = float(self._pitch_filter(np.array([pitch]), dt)[0])
        want = float(np.clip(PICK_WRIST_SCALE * math.degrees(filtered - self._pitch_zero), *PICK_WRIST_RANGE))
        step = PICK_WRIST_MAX_SPEED * dt
        self._wrist_teleop += float(np.clip(want - self._wrist_teleop, -step, step))

    def _offset(self, cue: np.ndarray) -> np.ndarray:
        assert self._origin is not None
        if self._frame == "robot":
            return self.robot_frame_scale * (cue - self._origin)
        if self._metric:
            d = cue - self._origin
            return self.metric_scale * np.array(
                [d[2], self._lateral_sign * d[0], -d[1]], dtype=np.float64
            )
        dx = (cue[0] - self._origin[0]) * IMAGE_ASPECT
        dy = cue[1] - self._origin[1]
        depth = self._origin[2] / max(cue[2], MIN_PALM_WIDTH) - 1.0
        return np.array(
            [DEPTH_GAIN * depth, self._lateral_sign * LATERAL_GAIN * dx, -VERTICAL_GAIN * dy],
            dtype=np.float64,
        )

    def solve(self, data, wrist: WristPosition | None) -> np.ndarray:
        now = time.perf_counter()
        dt = 0.0 if self._last_solve is None else min(now - self._last_solve, 0.2)
        self._last_solve = now
        if self._homing:
            return self._home_step(dt, data)
        if self._clutch_open:
            self.recenter()
            return self._q.copy()

        stale = wrist is None or now - wrist.stamp > WRIST_TIMEOUT
        source_changed = self._origin is not None and not stale and (
            wrist.metric != self._metric or wrist.frame != self._frame or wrist.epoch != self._epoch
        )
        if stale or source_changed:
            # Hand lost (or cue type changed): hold, re-anchor on the next detection.
            if self._origin is not None:
                self._origin = None
                self._anchor_ee = self._target.copy()
                self._anchor_rot = self._rot_target.copy()
                self._rot_origin = None
            if stale:
                return self._q.copy()

        if self._origin is None:
            self._metric = wrist.metric
            self._frame = wrist.frame
            self._epoch = wrist.epoch
            if self._frame == "robot":
                self._hold_until = now + self.robot_frame_hold_s
            self._filter = self._metric_filter if self._metric else self._image_filter
            self._origin = wrist.cue.copy()
            self._filter.reset(wrist.cue)
            if self._orient and wrist.hand_rot is not None:
                self._rot_origin = wrist.hand_rot.copy()
                self._rot_filter.reset(np.zeros(3))
            if wrist.hand_pitch is not None:
                # Keep the current wrist angle: re-acquiring the hand must not jump it.
                self._pitch_zero = wrist.hand_pitch - math.radians(self._wrist_teleop / PICK_WRIST_SCALE)
                self._pitch_filter.reset(np.array([wrist.hand_pitch]))
            return self._q.copy()

        if self._frame == "robot" and now < self._hold_until:
            # Settle hold: keep re-anchoring to the live sample so the settling never moves the arm.
            self._origin = wrist.cue.copy()
            self._filter.reset(wrist.cue)
            if self._orient and wrist.hand_rot is not None:
                self._rot_origin = wrist.hand_rot.copy()
                self._rot_filter.reset(np.zeros(3))
            return self._q.copy()

        cue = self._filter(wrist.cue, dt)
        self._update_wrist(wrist.hand_pitch, dt)
        if self._orient:
            self._update_orientation(wrist.hand_rot, dt)
        offset = self._anchor_ee + self._offset(cue) - self._rest_ee
        lo = self._clamp_lo.copy()
        if self._pick:  # a wrist tilted down hangs the hand lower: raise the floor to match
            deg, rise = zip(*PICK_WRIST_FLOOR_RISE)
            lo[2] += float(np.interp(self.wrist_deg, deg, rise))
        offset = np.clip(offset, lo, self._clamp_hi)
        goal = self._rest_ee + offset
        if self._pick:
            goal = _clamp_radius(goal, self._reach)

        step = goal - self._target
        max_step = self._max_ee_speed * dt
        dist = float(np.linalg.norm(step))
        if dist > max_step > 0.0:
            step *= max_step / dist
        elif max_step <= 0.0:
            step[:] = 0.0
        if self._reach_guard:
            q = self._ik_guarded(data, self._target + step, dt)
        else:
            self._target = self._target + step
            q = self._ik(data, self._target)
        if self._pick:
            q = self._limit_joint_step(q, dt)
        elif self._max_joint_speed is not None:
            q = self._limit_joint_step(q, dt, self._max_joint_speed)
        self._q = q
        return self._q.copy()

    def _meets(self, data, q: np.ndarray, target: np.ndarray, rot: np.ndarray, dt: float) -> bool:
        """The IK solution meets (target, rot), keeps REACH_JOINT_MARGIN and, with a joint speed cap,
        is one tick's move away."""
        import mujoco
        from scipy.spatial.transform import Rotation

        if self._max_joint_speed is not None and float(np.max(np.abs(q - self._q))) > self._max_joint_speed * dt + 1e-12:
            return False
        margin = np.minimum(q - self._lo, self._hi - q)
        now = np.minimum(self._q - self._lo, self._hi - self._q)
        if np.any((margin < REACH_JOINT_MARGIN) & (margin < now - 1e-9)):
            return False
        if self._table is not None and self._table_hand is not None:
            # the same arm candidate with the commanded hand (the ghost): the same rule
            low_p, low_f = self._table_lows_at(data, q, self._table_hand)
            off = self._table_offset
            if self._table_worse((low_p + off[0], low_f + off[1]), self._table_now_cmd):
                return False
        fk = self._fk_data
        fk.qpos[:] = data.qpos
        fk.qpos[:7] = q
        mujoco.mj_kinematics(self._model, fk)
        if self._table is not None:
            low_p, low_f = self._table_lows(fk)
            low_p, low_f = low_p + self._table_offset[0], low_f + self._table_offset[1]
            now_p, now_f = self._table_now
            t = self._table
            if (low_p < t.z + t.clearance and low_p < now_p - 1e-9) or (
                    low_f < t.z + t.finger_clearance and low_f < now_f - 1e-9):
                return False
        pos, cur = self.ee_pose(fk)
        return (float(np.linalg.norm(pos - target)) <= REACH_POS_TOL
                and Rotation.from_matrix(rot @ cur.T).magnitude() <= REACH_ROT_TOL)

    def _ik_guarded(self, data, goal: np.ndarray, dt: float) -> np.ndarray:
        """IK toward (goal, _rot_target); if it misses (out of reach, or more joint motion than
        ``max_joint_speed`` allows this tick), bisect the step from the last accepted (_target,
        rotation) toward it and keep the farthest pose the IK meets. Sets _target and _rot_target
        to what was accepted, so the target never runs ahead of the commanded pose."""
        import mujoco
        from scipy.spatial.transform import Rotation, Slerp

        if self._table is not None:
            # Lows of the commanded pose and of the actual one (sim state / hardware feedback in
            # ``data``): an arm that sags below its command (the sim arm hangs ~2.5 cm at J2/J4)
            # shifts every check down by that much, so the clearance holds for the real hand.
            fk = self._fk_data
            fk.qpos[:] = data.qpos
            mujoco.mj_kinematics(self._model, fk)
            actual = self._table_lows(fk)
            fk.qpos[:7] = self._q
            mujoco.mj_kinematics(self._model, fk)
            cmd = self._table_lows(fk)
            self._table_offset = (min(0.0, actual[0] - cmd[0]), min(0.0, actual[1] - cmd[1]))
            self._table_now = (cmd[0] + self._table_offset[0], cmd[1] + self._table_offset[1])
            if self._table_hand is not None:
                hand = self._table_lows_at(data, self._q, self._table_hand)
                self._table_now_cmd = (hand[0] + self._table_offset[0], hand[1] + self._table_offset[1])
        rot_goal = self._rot_target
        q = self._ik(data, goal)
        if self._meets(data, q, goal, rot_goal, dt):
            self._target = goal
            self._rot_accepted = rot_goal.copy()
            self.reach_limited = False
            return q
        self.reach_limited = True
        base_pos, base_rot = self._target.copy(), self._rot_accepted
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([base_rot, rot_goal])))
        lo, hi = 0.0, 1.0
        best: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        for _ in range(REACH_BISECT_STEPS):
            mid = 0.5 * (lo + hi)
            pos, rot = base_pos + mid * (goal - base_pos), slerp(mid).as_matrix()
            self._rot_target = rot
            qc = self._ik(data, pos)
            if self._meets(data, qc, pos, rot, dt):
                lo, best = mid, (qc, pos, rot)
            else:
                hi = mid
        if best is None:  # even a small step misses: stay at the last accepted target (no jump)
            best = (None, base_pos, base_rot)
        q, pos, rot = best
        # Slide along the edge: offer what is left of the step one base axis at a time, so pushing
        # diagonally into the reach edge still moves along it instead of sticking.
        self._rot_target = rot
        for axis in np.argsort(-np.abs(goal - pos)):
            if abs(goal[axis] - pos[axis]) < 1e-4:
                continue
            cand = pos.copy()
            cand[axis] = goal[axis]
            for frac in (1.0, 0.5, 0.25):
                trial = pos + frac * (cand - pos)
                qc = self._ik(data, trial)
                if self._meets(data, qc, trial, rot, dt):
                    q, pos = qc, trial
                    break
        if q is None:
            q = self._ik(data, pos)
        self._target, self._rot_target = pos, rot
        self._rot_accepted = rot.copy()
        return q

    def _update_orientation(self, hand_rot: np.ndarray | None, dt: float) -> None:
        """Rotate the EE goal by the hand's rotation since the anchor (filtered, rate-limited)."""
        from scipy.spatial.transform import Rotation

        if hand_rot is None:
            return
        if self._rot_origin is None:  # orientation arrived after the position anchor
            self._rot_origin = hand_rot.copy()
            self._anchor_rot = self._rot_target.copy()
            self._rot_filter.reset(np.zeros(3))
            return
        delta_cam = hand_rot @ self._rot_origin.T
        rotvec = Rotation.from_matrix(delta_cam).as_rotvec()
        rotvec = self._rot_filter(rotvec, dt)
        if self._frame == "robot":  # already a base-frame delta: no camera conjugation
            delta_robot = Rotation.from_rotvec(rotvec).as_matrix()
        else:
            delta_robot = self._cam_to_robot @ Rotation.from_rotvec(rotvec).as_matrix() @ self._cam_to_robot.T
        self.rotation_input = Rotation.from_matrix(delta_robot).as_rotvec()
        if not self._rotation.passthrough:
            delta_robot = self._shape_rotation(delta_robot)
        goal = delta_robot @ self._anchor_rot
        step = Rotation.from_matrix(goal @ self._rot_target.T).as_rotvec()
        angle = float(np.linalg.norm(step))
        max_step = self._rotation.max_speed_rad * dt
        if angle > max_step:
            step *= max_step / angle if angle > 0.0 else 0.0
        self._rot_target = Rotation.from_rotvec(step).as_matrix() @ self._rot_target

    def _shape_rotation(self, delta: np.ndarray) -> np.ndarray:
        """Base-frame rotation since the anchor → masked / deadbanded / scaled along the hand's
        roll, pitch, yaw axes at the anchor (see RotationShaping)."""
        from scipy.spatial.transform import Rotation

        shaping = self._rotation
        if shaping.gain == 0.0 or not shaping.axes:
            return np.eye(3)
        axes = self._anchor_rot @ self._hand_axes_local  # hand axes in the base frame (columns)
        comp = axes.T @ Rotation.from_matrix(delta).as_rotvec()
        for i, name in enumerate(ROTATION_AXES):
            if name not in shaping.axes:
                comp[i] = 0.0
        mag = float(np.linalg.norm(comp))
        deadband = math.radians(shaping.deadband_deg)
        if mag <= deadband:
            return np.eye(3)
        comp *= shaping.gain * (mag - deadband) / mag
        return Rotation.from_rotvec(axes @ comp).as_matrix()

    @property
    def ee_rotation_target(self) -> np.ndarray:
        return self._rot_target.copy()

    def _ee_pos(self, data) -> np.ndarray:
        """World position of the IK target point (EE body origin, or the wrist-axis anchor)."""
        pos = np.array(data.xpos[self._ee], dtype=np.float64)
        if self._ee_point is None:
            return pos
        return pos + np.asarray(data.xmat[self._ee], dtype=np.float64).reshape(3, 3) @ self._ee_point

    def _jac(self, data, jacp: np.ndarray, jacr: np.ndarray | None) -> None:
        import mujoco

        if self._ee_point is None:
            mujoco.mj_jacBody(self._model, data, jacp, jacr, self._ee)
        else:
            mujoco.mj_jac(self._model, data, jacp, jacr, self._ee_pos(data), self._ee)

    def ee_pose(self, data) -> tuple[np.ndarray, np.ndarray]:
        """(position, 3x3 orientation) of the IK target frame in ``data``'s current state."""
        return self._ee_pos(data), np.array(data.xmat[self._ee], dtype=np.float64).reshape(3, 3)

    def _limit_joint_step(self, q: np.ndarray, dt: float, speed: float = PICK_MAX_JOINT_SPEED) -> np.ndarray:
        """Scale the whole joint step down uniformly (keeps J7 = pitch - J2 - J4 exact)."""
        step = q - self._q
        ratio = float(np.max(np.abs(step))) / max(speed * dt, 1e-9)
        return self._q + step / ratio if ratio > 1.0 else q

    def _ik(self, data, target: np.ndarray) -> np.ndarray:
        import mujoco

        if self._pick:
            return self._ik_pick(data, target)
        if self._orient:
            return self._ik_6dof(data, target)
        q_save = np.array(data.qpos[:7], dtype=np.float64)
        q = self._q.copy()
        jacp = np.zeros((3, self._model.nv))
        eye7 = np.eye(7)
        try:
            for _ in range(IK_ITERS):
                data.qpos[:7] = q
                mujoco.mj_forward(self._model, data)
                err = target - self._ee_pos(data)
                self._jac(data, jacp, None)
                j = jacp[:, :7]
                j_pinv = j.T @ np.linalg.inv(j @ j.T + DAMPING * np.eye(3))
                dq = j_pinv @ err
                dq += (eye7 - j_pinv @ j) @ (NULLSPACE_GAIN * (self._rest_q - q))
                dq = np.clip(dq, -STEP_CLIP, STEP_CLIP)
                q = np.clip(q + dq, self._lo, self._hi)
                if float(np.linalg.norm(err)) < 1e-4:
                    break
            return q
        except np.linalg.LinAlgError:
            return self._q.copy()
        finally:
            data.qpos[:7] = q_save
            mujoco.mj_forward(self._model, data)

    def _ik_6dof(self, data, target: np.ndarray) -> np.ndarray:
        """Position + orientation (``_rot_target``) over all seven joints, damped least squares
        with the spare DoF pulled toward the home pose."""
        import mujoco
        from scipy.spatial.transform import Rotation

        q_save = np.array(data.qpos[:7], dtype=np.float64)
        q = self._q.copy()
        jacp = np.zeros((3, self._model.nv))
        jacr = np.zeros((3, self._model.nv))
        eye7 = np.eye(7)
        try:
            for _ in range(IK_ITERS):
                data.qpos[:7] = q
                mujoco.mj_forward(self._model, data)
                pos_err = target - self._ee_pos(data)
                cur = np.asarray(data.xmat[self._ee], dtype=np.float64).reshape(3, 3)
                rot_err = Rotation.from_matrix(self._rot_target @ cur.T).as_rotvec()
                self._jac(data, jacp, jacr)
                j = np.vstack([jacp[:, :7], ORIENT_WEIGHT * jacr[:, :7]])
                err = np.concatenate([pos_err, ORIENT_WEIGHT * rot_err])
                j_pinv = j.T @ np.linalg.inv(j @ j.T + DAMPING * np.eye(6))
                dq = j_pinv @ err
                dq += (eye7 - j_pinv @ j) @ (NULLSPACE_GAIN * (self._rest_q - q))
                dq = np.clip(dq, -STEP_CLIP, STEP_CLIP)
                q = np.clip(q + dq, self._lo, self._hi)
                if float(np.linalg.norm(pos_err)) < 1e-4 and float(np.linalg.norm(rot_err)) < 1e-3:
                    break
            return q
        except np.linalg.LinAlgError:
            return self._q.copy()
        finally:
            data.qpos[:7] = q_save
            mujoco.mj_forward(self._model, data)

    def _ik_pick(self, data, target: np.ndarray) -> np.ndarray:
        """Position IK over J1, J2, J4 with J3/J5/J6 at 0 and J7 holding the hand tilt."""
        import mujoco

        q_save = np.array(data.qpos[:7], dtype=np.float64)
        wrist_save = self._pin_wrist(data)
        q = self._q.copy()
        q[list(PICK_LOCKED)] = 0.0
        act = [0, 1, 3]
        jacp = np.zeros((3, self._model.nv))
        try:
            for _ in range(IK_ITERS):
                q[6] = self._pick_pitch - q[1] - q[3]
                data.qpos[:7] = q
                mujoco.mj_forward(self._model, data)
                err = target - self._ee_pos(data)
                if float(np.linalg.norm(err)) < 1e-4:
                    break
                self._jac(data, jacp, None)
                j = jacp[:, :7].copy()
                j[:, 1] -= j[:, 6]  # J7 moves by -(dJ2 + dJ4)
                j[:, 3] -= j[:, 6]
                ja = j[:, act]
                dq = ja.T @ np.linalg.solve(ja @ ja.T + DAMPING * np.eye(3), err)
                q[act] = np.clip(q[act] + np.clip(dq, -STEP_CLIP, STEP_CLIP), self._lo[act], self._hi[act])
                q[3] = max(q[3], PICK_J4_MIN)
                # J7 = PICK_PITCH - J2 - J4 must stay inside its limits, so bound J2 + J4.
                q[3] = np.clip(q[3], self._pick_pitch - self._hi[6] - q[1], self._pick_pitch - self._lo[6] - q[1])
                if q[3] < PICK_J4_MIN:  # only J2 can restore the bound without flipping
                    q[3] = PICK_J4_MIN
                    q[1] = np.clip(self._pick_pitch - self._hi[6] - q[3], self._lo[1], self._hi[1])
            q[6] = np.clip(self._pick_pitch - q[1] - q[3], self._lo[6], self._hi[6])
            return q
        except np.linalg.LinAlgError:
            return self._q.copy()
        finally:
            data.qpos[:7] = q_save
            if wrist_save is not None:
                data.qpos[self._wrist_adr] = wrist_save
            mujoco.mj_forward(self._model, data)
