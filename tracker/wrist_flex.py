"""Orca wrist flexion from the glove's hand direction relative to the tracker forearm (method A-grav).

The tracker is strapped to the distal forearm, so it measures the forearm; the Rokoko glove measures
the hand. The Orca wrist has one DoF (flexion/extension), so only the hand's rotation about the
forearm's flexion axis is wanted. It is solved against gravity, which both sensors share, so the
yaw between the Rokoko world and the tracker world never enters (it is not stable across sessions).

Model (tracker world, OpenVR, +y up). Forearm axis ``a`` (elbow → wrist) and dorsal normal ``n``
(back of the forearm) are fixed in the tracker frame (``ForearmCalibration``). A wrist extension θ
about the flexion axis turns the hand direction to ``h = a cos θ + n sin θ``; only its height is
observed from the glove (``sin e_h``, the wrist→middle-MCP direction's vertical component), so

    sin e_h = a_y cos θ + n_y sin θ      → solved for θ (root nearest the previous value).

The height changes with θ at rate ``|−a_y sin θ + n_y cos θ|``. When the forearm is rolled (thumb up)
or the hand points straight up/down, the rate falls and θ becomes unobservable: below
``min_sensitivity`` the estimate holds. Radial/ulnar deviation has no Orca DoF and is ignored; with a
rolled forearm it would leak into θ, which the same gate limits.

Validated offline on 2026-12-04 test 9 (hand fixed on the desk, forearm moved): flexion error vs the
tracker reference median 4.6° / p90 9.8°, deviation leak 1.4° / 4.0°.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

UP_W = np.array([0.0, 1.0, 0.0])  # OpenVR world up; Rokoko's world is y-up as well
ORCA_WRIST_LIMITS_DEG = (-65.0, 35.0)  # model range; + = flexion (fingers toward the palm)
DEFAULT_MIN_SENSITIVITY = 0.5  # ≈ forearm roll beyond 60° → hold
DEFAULT_MAX_SPEED_DEG = 120.0  # deg/s of Orca wrist command
# Position-first (arm hand pitch fixed 45 deg down): the arm already points the hand at the table, so
# the operator's own grasp/lift flexion (p2_mvp_pick_02: median 26 deg, 14 % pinned at the +35 limit
# while carrying) stacked on top to 70-80 deg below horizontal. A soft deadband keeps a relaxed
# wrist (+-10 deg of drift) at the Orca neutral; beyond it 0.6 deg per deg, flexion capped at +20
# (hand at most 50 deg down with down30, 65 with down45).
POSITION_FIRST_WRIST = {"gain": 0.6, "deadband_deg": 10.0, "max_flex_deg": 20.0}


@dataclass
class ForearmCalibration:
    axis_t: np.ndarray  # forearm axis, elbow → wrist, tracker frame (unit)
    dorsal_t: np.ndarray  # dorsal normal ⟂ axis_t, tracker frame (unit); extension turns the hand toward it
    theta0_rad: float = 0.0  # glove hand direction vs forearm axis with the wrist straight (neutral)
    source: str = ""

    def __post_init__(self) -> None:
        a = np.asarray(self.axis_t, dtype=np.float64)
        n = np.asarray(self.dorsal_t, dtype=np.float64)
        a = a / np.linalg.norm(a)
        n = n - (n @ a) * a
        self.axis_t = a
        self.dorsal_t = n / np.linalg.norm(n)
        self.theta0_rad = float(self.theta0_rad)

    def to_dict(self) -> dict:
        return {
            "axis_t": [float(v) for v in self.axis_t],
            "dorsal_t": [float(v) for v in self.dorsal_t],
            "theta0_deg": math.degrees(self.theta0_rad),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ForearmCalibration":
        return cls(np.array(d["axis_t"], dtype=np.float64), np.array(d["dorsal_t"], dtype=np.float64),
                   math.radians(float(d.get("theta0_deg", 0.0))), str(d.get("source", "")))


def forearm_from_lift(r_wt_neutral: np.ndarray, lift_rotvecs_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forearm axis and dorsal normal in the tracker frame.

    ``r_wt_neutral``: tracker orientation with the palm flat on a table, forearm level.
    ``lift_rotvecs_t``: tracker rotations (rotation vectors in the neutral tracker frame) while the
    elbow is lifted with the palm kept on the table, i.e. rotations about the wrist's flexion axis.
    The flexion axis is their mean direction; the dorsal normal is world-up at neutral, and the
    forearm axis points so that lifting the elbow tilts it down (elbow → wrist).
    """
    v = np.asarray(lift_rotvecs_t, dtype=np.float64)
    v = v[np.linalg.norm(v, axis=1) > math.radians(8.0)]
    if len(v) < 10:
        raise ValueError("lift the elbow further (needs rotations > 8° with the palm on the table)")
    v = v * np.sign(v @ v[0])[:, None]
    flex = v.mean(axis=0)
    flex /= np.linalg.norm(flex)
    up_t = np.asarray(r_wt_neutral, dtype=np.float64).T @ UP_W
    dorsal = up_t - (up_t @ flex) * flex
    dorsal /= np.linalg.norm(dorsal)
    axis = np.cross(flex, dorsal)
    # elbow up ⇒ the elbow → wrist axis tilts down: check with the largest lift
    big = v[np.argmax(np.linalg.norm(v, axis=1))]
    from scipy.spatial.transform import Rotation

    lifted = np.asarray(r_wt_neutral) @ Rotation.from_rotvec(big).as_matrix()
    if (lifted @ axis) @ UP_W > 0:
        axis = -axis
    return axis, dorsal


def hand_sin_elevation(positions: np.ndarray) -> float | None:
    """Vertical component of the unit wrist→middle-MCP direction from raw Rokoko positions (y up)."""
    p = np.asarray(positions, dtype=np.float64)
    d = p[9] - p[0]
    norm = float(np.linalg.norm(d))
    if not np.all(np.isfinite(d)) or norm < 1e-6:
        return None
    return float(d[1] / norm)


def solve_flexion(a_y: float, n_y: float, sin_elev: float, prev: float) -> tuple[float, float]:
    """(θ, sensitivity) for ``sin_elev = a_y cos θ + n_y sin θ``; the root nearest ``prev``."""
    r = math.hypot(a_y, n_y)
    phi = math.atan2(n_y, a_y)
    c = math.acos(max(-1.0, min(1.0, sin_elev / max(r, 1e-9))))
    roots = [math.remainder(phi + c, math.tau), math.remainder(phi - c, math.tau)]
    theta = min(roots, key=lambda x: abs(math.remainder(x - prev, math.tau)))
    return theta, abs(-a_y * math.sin(theta) + n_y * math.cos(theta))


class WristFlexEstimator:
    """Tracker forearm + glove hand → Orca wrist command (deg), with hold, limits and a rate limit.

    ``update`` returns the command to send, or ``None`` while no valid estimate has been made yet.
    Missing inputs or an unobservable pose keep the last command (hold).
    """

    def __init__(self, calibration: ForearmCalibration, gain: float = 1.0,
                 min_sensitivity: float = DEFAULT_MIN_SENSITIVITY,
                 max_speed_deg: float = DEFAULT_MAX_SPEED_DEG,
                 limits_deg: tuple[float, float] = ORCA_WRIST_LIMITS_DEG,
                 deadband_deg: float = 0.0) -> None:
        self.cal = calibration
        self.gain = float(gain)
        self.deadband_deg = float(deadband_deg)  # soft: |flexion| - deadband, continuous at the edge
        self.min_sensitivity = float(min_sensitivity)
        self.max_speed_deg = float(max_speed_deg)
        self.limits_deg = (float(limits_deg[0]), float(limits_deg[1]))
        self._theta = 0.0  # raw extension estimate (rad), continuity reference
        self.command_deg: float | None = None
        self.sensitivity = 0.0
        self.raw_deg = math.nan  # glove flexion vs neutral before deadband/gain (+ = flexion)
        self.forearm_elev_deg = math.nan  # tracker forearm axis above horizontal
        self.holding = True
        self.counts = {"updates": 0, "held_input": 0, "held_unobservable": 0}

    def reset(self) -> None:
        self._theta = 0.0
        self.command_deg = None
        self.holding = True

    def target_deg(self, r_wt: np.ndarray, sin_elev: float) -> float | None:
        """Unlimited Orca wrist target (deg) for one sample, or None if unobservable."""
        r = np.asarray(r_wt, dtype=np.float64)
        a_y = float((r @ self.cal.axis_t) @ UP_W)
        n_y = float((r @ self.cal.dorsal_t) @ UP_W)
        theta, sens = solve_flexion(a_y, n_y, sin_elev, self._theta)
        self.sensitivity = sens
        self.forearm_elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, a_y))))
        if sens < self.min_sensitivity:
            return None
        self._theta = theta
        extension = theta - self.cal.theta0_rad
        self.raw_deg = -math.degrees(extension)
        if self.deadband_deg <= 0.0:
            return -math.degrees(self.gain * extension)  # Orca + = flexion
        excess = max(abs(self.raw_deg) - self.deadband_deg, 0.0)
        return math.copysign(self.gain * excess, self.raw_deg)

    def update(self, r_wt: np.ndarray | None, sin_elev: float | None, dt: float) -> float | None:
        self.counts["updates"] += 1
        if r_wt is None or sin_elev is None or not np.all(np.isfinite(r_wt)) or not math.isfinite(sin_elev):
            self.counts["held_input"] += 1
            self.holding = True
            return self.command_deg
        want = self.target_deg(r_wt, sin_elev)
        if want is None:
            self.counts["held_unobservable"] += 1
            self.holding = True
            return self.command_deg
        self.holding = False
        want = min(max(want, self.limits_deg[0]), self.limits_deg[1])
        if self.command_deg is None:
            self.command_deg = 0.0  # start from the Orca home and ramp toward the estimate
        step = self.max_speed_deg * max(dt, 0.0)
        self.command_deg += max(-step, min(step, want - self.command_deg))
        return self.command_deg
