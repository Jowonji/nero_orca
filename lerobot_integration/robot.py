"""LeRobot ``Robot`` adapter for NERO + ORCA that delegates to the existing safety path.

This adapter never opens a port, enables torque, calibrates or talks to an SDK. The operator's
process builds and connects the existing ``hardware.NeroOutput`` / ``hardware.OrcaOutput`` (and the
cameras) exactly as today, then hands them in:

    backend = ExistingSafetyPathBackend(nero_output, orca_output)
    robot = NeroOrcaRobot(NeroOrcaRobotConfig(), backend=backend, cameras={...})
    robot.connect()               # checks one read; connects nothing
    obs = robot.get_observation() # contract.py keys; raises ObservationInvalid unless allowed
    robot.send_action(action)     # default dispatch "no_send": nothing reaches the backend

``dispatch="delegate"`` passes the action to ``NeroOutput.send`` (joint clip, 0.6 rad/s, 20 deg
tracking-error hold, stale-feedback hold) and to ``OrcaOutput.send`` after the same ROM clamp
orca_core applies (``OrcaHandConfig.clamp_joint_positions``). Those paths only send in their
``real`` mode, and this backend refuses a ``real`` device unless it was built with
``allow_real_dispatch=True``; policy execution on hardware is a separately approved stage.

The adapter adds two gates in front of the existing path: a malformed action (missing / extra
key, non-finite value) and a delegate dispatch after an invalid or stale observation are rejected
without reaching any device.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot

from .contract import (
    CAMERAS,
    JOINT_NAMES,
    N_JOINTS,
    NERO_JOINTS,
    ORCA_JOINTS,
    ROBOT_ACTION_FEATURES,
    ROBOT_STATE_FEATURES,
    DispatchRecord,
    ObservationMeta,
    dict_from_vector,
)

logger = logging.getLogger(__name__)

DISPATCH_MODES = ("no_send", "delegate")
N_NERO = len(NERO_JOINTS)


class ObservationInvalid(RuntimeError):
    def __init__(self, meta: ObservationMeta) -> None:
        super().__init__("; ".join(meta.problems) or "invalid observation")
        self.meta = meta


# ----------------------------------------------------------------------------- backend


@dataclass
class BackendReading:
    nero_deg: np.ndarray | None  # (7,) model-frame deg, None = no feedback
    nero_stamp: float | None
    nero_fresh: bool
    orca_deg: dict[str, float] | None
    orca_issues: dict[str, Any] = field(default_factory=dict)
    orca_read_start: float | None = None
    orca_read_end: float | None = None


@dataclass
class Delivery:
    delivered: np.ndarray  # (24,) deg, NaN = not sent
    nero_status: str
    orca_status: str
    reasons: list[str] = field(default_factory=list)


class SafetyBackend(Protocol):
    def read(self) -> BackendReading: ...
    def deliver(self, requested_deg: np.ndarray) -> Delivery: ...


class RgbSource(Protocol):
    def read(self) -> tuple[np.ndarray, float]:
        """(H x W x 3 uint8 RGB, monotonic capture stamp in s)."""


class ExistingSafetyPathBackend:
    """``hardware.NeroOutput`` + ``hardware.OrcaOutput`` behind the ``SafetyBackend`` protocol.

    The outputs must already be connected by their owner; this class only refreshes (reads) and
    calls ``send``. It must be the only caller of these outputs in the process.
    """

    def __init__(self, nero: Any, orca: Any, *, allow_real_dispatch: bool = False) -> None:
        self.nero = nero
        self.orca = orca
        self.allow_real_dispatch = bool(allow_real_dispatch)

    @property
    def modes(self) -> tuple[str, str]:
        return self.nero.mode, self.orca.mode

    def read(self) -> BackendReading:
        q = self.nero.refresh() if self.nero.hardware else None
        nero_deg = None if q is None else np.rad2deg(np.asarray(q, dtype=np.float64))
        stamp = getattr(self.nero, "_stamp", None) if q is not None else None
        orca_deg = issues = None
        t0 = t1 = None
        if self.orca.hardware:
            t0 = time.monotonic()
            orca_deg = self.orca.refresh()
            t1 = time.monotonic()
            issues = self.orca.readback_issues
        return BackendReading(
            nero_deg=nero_deg,
            nero_stamp=stamp,
            nero_fresh=bool(q is not None and self.nero.feedback_fresh()),
            orca_deg=None if orca_deg is None else dict(orca_deg),
            orca_issues=dict(issues or {}),
            orca_read_start=t0,
            orca_read_end=t1,
        )

    def deliver(self, requested_deg: np.ndarray) -> Delivery:
        delivered = np.full(N_JOINTS, np.nan)
        reasons: list[str] = []

        # NERO: NeroOutput.send clips, rate-limits and holds; it returns what it sent (or None).
        if self.nero.mode == "real" and not self.allow_real_dispatch:
            nero_status = "rejected"
            reasons.append("nero real mode: real dispatch not allowed for this backend")
        else:
            sent = self.nero.send(np.deg2rad(requested_deg[:N_NERO]))
            if sent is not None:
                delivered[:N_NERO] = np.rad2deg(np.asarray(sent, dtype=np.float64))
                nero_status = "sent"
            elif self.nero.mode == "real":
                nero_status = "held"
                reasons.append(f"nero held: {getattr(self.nero, '_hold_reason', '') or 'unknown'}")
            else:
                nero_status = "not_sent"
                reasons.append(f"nero mode {self.nero.mode}: existing path does not send")

        # ORCA: OrcaOutput.send sends only in real mode; orca_core clamps to ROM before sending.
        if self.orca.mode != "real":
            orca_status = "not_sent"
            reasons.append(f"orca mode {self.orca.mode}: existing path does not send")
        elif not self.allow_real_dispatch:
            orca_status = "rejected"
            reasons.append("orca real mode: real dispatch not allowed for this backend")
        else:
            from orca_core import OrcaJointPositions

            target = OrcaJointPositions(
                {j: float(v) for j, v in zip(ORCA_JOINTS, requested_deg[N_NERO:])}
            )
            clamped = self.orca.config.clamp_joint_positions(target)
            self.orca.send(clamped)
            data = clamped.as_dict() if hasattr(clamped, "as_dict") else dict(clamped.data)
            delivered[N_NERO:] = [float(data[j]) for j in ORCA_JOINTS]
            orca_status = "sent"
        return Delivery(delivered, nero_status, orca_status, reasons)


class LeRobotCameraSource:
    """Wrap an already connected LeRobot ``Camera`` as an ``RgbSource``.

    ``crop="left_half"`` takes the left eye of a side-by-side ZED2i UVC frame. The stamp is the
    monotonic time ``async_read`` returned, not the sensor exposure time (the SDK time base is
    not measured yet).
    """

    def __init__(self, camera: Any, crop: str | None = None) -> None:
        if crop not in (None, "left_half"):
            raise ValueError(f"unknown crop {crop!r}")
        self.camera = camera
        self.crop = crop

    def read(self) -> tuple[np.ndarray, float]:
        frame = np.asarray(self.camera.async_read())
        stamp = time.monotonic()
        if self.crop == "left_half":
            frame = frame[:, : frame.shape[1] // 2]
        return frame, stamp


# ----------------------------------------------------------------------------- robot


@RobotConfig.register_subclass("nero_orca")
@dataclass(kw_only=True)
class NeroOrcaRobotConfig(RobotConfig):
    dispatch: str = "no_send"
    # Raise ObservationInvalid on a missing/stale/readback-flagged joint or an invalid image unless
    # this is set; when set, every invalid joint (missing, stale NERO feedback, ORCA readback issue)
    # is NaN, invalid images are zeros, and ``last_observation_meta`` says why.
    allow_invalid_observation: bool = False
    max_image_age_s: float = 0.2
    # delegate dispatch needs a valid observation no older than this
    max_observation_age_s: float = 0.25

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.dispatch not in DISPATCH_MODES:
            raise ValueError(f"dispatch must be one of {DISPATCH_MODES}, got {self.dispatch!r}")


class NeroOrcaRobot(Robot):
    config_class = NeroOrcaRobotConfig
    name = "nero_orca"

    def __init__(
        self,
        config: NeroOrcaRobotConfig,
        backend: SafetyBackend | None = None,
        cameras: dict[str, RgbSource] | None = None,
    ) -> None:
        # Robot.__init__ would create a calibration directory; calibration belongs to the existing
        # operations path, so only the attributes are set here.
        self.config = config
        self.robot_type = self.name
        self.id = config.id
        self.calibration_dir = config.calibration_dir
        self.calibration = {}
        self.backend = backend
        self.cameras = dict(cameras or {})
        self._connected = False
        self.last_observation_meta: ObservationMeta | None = None
        self.last_dispatch: DispatchRecord | None = None

    # -- features ---------------------------------------------------------------------
    @property
    def observation_features(self) -> dict:
        return {**ROBOT_STATE_FEATURES, **{c.key: c.shape for c in CAMERAS}}

    @property
    def action_features(self) -> dict:
        return dict(ROBOT_ACTION_FEATURES)

    # -- lifecycle --------------------------------------------------------------------
    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True  # owned by the existing operations path; never run from here

    def connect(self, calibrate: bool = True) -> None:
        if self.backend is None:
            raise RuntimeError(
                "nero_orca: inject an operator-connected backend; this adapter opens no device"
            )
        missing = [c.key for c in CAMERAS if c.key not in self.cameras]
        if missing:
            raise RuntimeError(f"nero_orca: missing camera sources {missing}")
        self._connected = True

    def calibrate(self) -> None:
        raise RuntimeError("nero_orca: calibration is done by the existing operations path only")

    def configure(self) -> None:
        pass

    def disconnect(self) -> None:
        # Devices belong to their owner; nothing is closed here.
        self._connected = False

    # -- observation ------------------------------------------------------------------
    def get_observation(self) -> dict[str, Any]:
        if not self._connected:
            raise RuntimeError("nero_orca: not connected")
        assert self.backend is not None
        t_req = time.monotonic()
        reading = self.backend.read()
        problems: list[str] = []
        state = np.full(N_JOINTS, np.nan)
        valid = np.zeros(N_JOINTS, dtype=bool)

        if reading.nero_deg is None:
            problems.append("nero: no joint feedback")
        else:
            q = np.asarray(reading.nero_deg, dtype=np.float64).reshape(-1)
            if q.shape != (N_NERO,) or not np.all(np.isfinite(q)):
                problems.append("nero: malformed joint feedback")
            elif not reading.nero_fresh:
                problems.append("nero: stale joint feedback")  # stays NaN: an invalid joint is never a value
            else:
                state[:N_NERO] = q
                valid[:N_NERO] = True

        hand = reading.orca_deg
        if hand is None:
            problems.append("orca: no joint feedback")
        else:
            for i, jid in enumerate(ORCA_JOINTS, start=N_NERO):
                v = hand.get(jid)
                if v is None or not math.isfinite(float(v)):
                    problems.append(f"orca {jid}: missing")
                    continue
                if jid in reading.orca_issues:
                    problems.append(f"orca {jid}: readback issue")  # stays NaN
                    continue
                state[i] = float(v)
                valid[i] = True

        obs: dict[str, Any] = {name: float(v) for name, v in zip(JOINT_NAMES, state)}
        stamps: dict[str, float | None] = {}
        image_valid: dict[str, bool] = {}
        for cam in CAMERAS:
            ok = False
            img = None
            stamp = None
            try:
                img, stamp = self.cameras[cam.key].read()
                img = np.asarray(img)
                age = time.monotonic() - float(stamp)
                if img.shape != cam.shape or img.dtype != np.uint8:
                    problems.append(f"{cam.key}: shape {img.shape} {img.dtype}, expected {cam.shape} uint8")
                elif age > self.config.max_image_age_s:
                    problems.append(f"{cam.key}: frame {age:.3f}s old")
                else:
                    ok = True
            except Exception as exc:  # a camera error is an invalid frame, not a crash
                problems.append(f"{cam.key}: read failed ({exc})")
            stamps[cam.key] = stamp
            image_valid[cam.key] = ok
            obs[cam.key] = img if ok else np.zeros(cam.shape, dtype=np.uint8)

        t_done = time.monotonic()
        meta = ObservationMeta(
            t_request=t_req,
            t_done=t_done,
            nero_stamp=reading.nero_stamp,
            nero_age_s=None if reading.nero_stamp is None else t_done - reading.nero_stamp,
            orca_read_start=reading.orca_read_start,
            orca_read_end=reading.orca_read_end,
            image_stamps=stamps,
            joint_valid=valid,
            image_valid=image_valid,
            problems=problems,
        )
        self.last_observation_meta = meta
        if not meta.valid and not self.config.allow_invalid_observation:
            raise ObservationInvalid(meta)
        return obs

    # -- action -----------------------------------------------------------------------
    def send_action(self, action: dict[str, Any]) -> dict[str, float]:
        """Returns what the safety path delivered per joint (NaN = not delivered)."""
        if not self._connected:
            raise RuntimeError("nero_orca: not connected")
        assert self.backend is not None
        t_req = time.monotonic()
        mode = self.config.dispatch
        requested = np.full(N_JOINTS, np.nan)
        reasons: list[str] = []

        keys = set(action)
        if keys != set(JOINT_NAMES):
            reasons.append(
                f"action keys: missing {sorted(set(JOINT_NAMES) - keys)}, extra {sorted(keys - set(JOINT_NAMES))}"
            )
        else:
            try:
                requested = np.array([float(action[n]) for n in JOINT_NAMES], dtype=np.float64)
            except (TypeError, ValueError) as exc:
                reasons.append(f"action not numeric ({exc})")
            else:
                if not np.all(np.isfinite(requested)):
                    reasons.append("action has non-finite values")

        if not reasons and mode == "delegate":
            meta = self.last_observation_meta
            if meta is None or not meta.valid:
                reasons.append("no valid observation before dispatch")
            elif t_req - meta.t_done > self.config.max_observation_age_s:
                reasons.append(f"observation {t_req - meta.t_done:.3f}s old")

        if reasons:
            record = DispatchRecord(
                t_req, time.monotonic(), mode, requested, np.full(N_JOINTS, np.nan),
                "rejected", "rejected", reasons,
            )
        elif mode == "no_send":
            record = DispatchRecord(
                t_req, time.monotonic(), mode, requested, np.full(N_JOINTS, np.nan),
                "not_sent", "not_sent", ["dispatch no_send"],
            )
        else:
            d = self.backend.deliver(requested.copy())
            record = DispatchRecord(
                t_req, time.monotonic(), mode, requested, d.delivered,
                d.nero_status, d.orca_status, d.reasons,
            )
        self.last_dispatch = record
        if record.reasons and record.nero_status == "rejected":
            logger.warning("nero_orca action rejected: %s", "; ".join(record.reasons))
        return dict_from_vector(record.delivered)
