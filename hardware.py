"""Real Nero arm (pyAgxArm over CAN) and Orca hand (orca_core over USB) drivers.

Each device runs in one of three output modes:

- ``sim``: no hardware; MuJoCo physics follows the command.
- ``shadow``: connect and read joint state only. Commands are computed and drawn
  as a ghost in the viewer but never sent (no enable, no torque).
- ``real``: connect, enable, and send commands with conservative safety limits.

Joint angles are radians for Nero and degrees (``OrcaJointPositions``) for Orca,
matching each SDK. ``NERO_JOINT_SIGN`` / ``NERO_JOINT_OFFSET`` map real → model
angles; verify them with ``mirror_real.py`` before using ``real``.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Protocol

import numpy as np

from limits import JOINTS, REST_QPOS

logger = logging.getLogger(__name__)

OUTPUT_MODES = ("sim", "shadow", "real")

# model_q = sign * real_q + offset (rad). Identity until checked on the real arm.
NERO_JOINT_SIGN = np.ones(7, dtype=np.float64)
NERO_JOINT_OFFSET = np.zeros(7, dtype=np.float64)

NERO_DEFAULT_SPEED_PERCENT = 20
NERO_MAX_JOINT_SPEED = 0.6  # rad/s cap on streamed teleop commands
NERO_MAX_TRACKING_ERROR = 0.35  # rad; larger command-vs-state gap → hold, don't send
NERO_FEEDBACK_TIMEOUT = 0.25  # s; older joint feedback → hold, don't send
NERO_CONNECT_TIMEOUT = 3.0
NERO_HOME_TIMEOUT = 20.0
NERO_HOME_TOLERANCE = 0.03  # rad


class NeroDevice(Protocol):
    def connect(self) -> None: ...
    def read_q(self) -> tuple[np.ndarray, float] | None: ...
    def enable(self, speed_percent: int) -> None: ...
    def send_q(self, q: np.ndarray) -> None: ...
    def close(self) -> None: ...


class OrcaDevice(Protocol):
    config: object

    def connect(self) -> None: ...
    def read_deg(self) -> dict[str, float]: ...
    def enable(self) -> None: ...
    def send_deg(self, positions: object, num_steps: int = 1) -> None: ...
    def close(self) -> None: ...


def model_from_real(q_real: np.ndarray) -> np.ndarray:
    return NERO_JOINT_SIGN * np.asarray(q_real, dtype=np.float64) + NERO_JOINT_OFFSET


def real_from_model(q_model: np.ndarray) -> np.ndarray:
    return (np.asarray(q_model, dtype=np.float64) - NERO_JOINT_OFFSET) * NERO_JOINT_SIGN


class PyAgxNero:
    """Nero over pyAgxArm. Angles in and out are model-frame radians."""

    def __init__(self, channel: str = "can0", interface: str = "socketcan") -> None:
        self._channel = channel
        self._interface = interface
        self._robot = None
        self._feedback_ts: float | None = None
        self._feedback_seen = 0.0

    def _create_robot(self):
        from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config

        cfg = create_agx_arm_config(
            robot=ArmModel.NERO,
            firmeware_version=NeroFW.DEFAULT,
            interface=self._interface,
            channel=self._channel,
        )
        return AgxArmFactory.create_arm(cfg)

    def connect(self) -> None:
        self._robot = self._create_robot()
        self._robot.connect()
        deadline = time.monotonic() + NERO_CONNECT_TIMEOUT
        while self.read_q() is None:
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"no Nero joint feedback on {self._interface}:{self._channel} within "
                    f"{NERO_CONNECT_TIMEOUT:.0f}s (arm powered? CAN up at 1000000 bit/s?)"
                )
            time.sleep(0.05)
        logger.info("Nero connected on %s:%s", self._interface, self._channel)

    def read_q(self) -> tuple[np.ndarray, float] | None:
        assert self._robot is not None
        ja = self._robot.get_joint_angles()
        if ja is None:
            return None
        # The SDK returns its last cached frame; only a new CAN timestamp counts as fresh.
        if ja.timestamp != self._feedback_ts:
            self._feedback_ts = ja.timestamp
            self._feedback_seen = time.monotonic()
        return model_from_real(np.asarray(ja.msg, dtype=np.float64)), self._feedback_seen

    def enable(self, speed_percent: int) -> None:
        assert self._robot is not None
        deadline = time.monotonic() + NERO_CONNECT_TIMEOUT
        while not self._robot.enable():
            if time.monotonic() > deadline:
                raise RuntimeError("Nero joints did not enable")
            time.sleep(0.01)
        self._robot.set_speed_percent(int(speed_percent))
        self._robot.set_motion_mode(self._robot.OPTIONS.MOTION_MODE.J)
        logger.warning("Nero ENABLED (speed %d%%)", speed_percent)

    def send_q(self, q: np.ndarray) -> None:
        assert self._robot is not None
        self._robot.move_j([float(v) for v in real_from_model(q)])

    def close(self) -> None:
        # Joints stay enabled: disabling an arm carrying the hand can let it drop.
        if self._robot is not None:
            logger.warning("Nero left enabled at its last pose; disable it from a safe pose")
        self._robot = None


class OrcaCoreHand:
    """Orca hand over orca_core. Positions are degrees keyed by joint id."""

    def __init__(self, model_path: str | None = None) -> None:
        """``model_path``: orca_core hand ``config.yaml`` (or model dir, orca_core permitting)."""
        from orca_core import OrcaHand

        self._hand = OrcaHand(model_path)
        self.config = self._hand.config
        self._enabled = False

    def connect(self) -> None:
        ok, message = self._hand.connect()
        if not ok:
            raise RuntimeError(f"Orca hand failed to connect: {message}")
        logger.info("Orca hand connected (%s)", message)
        # Feetech: one GroupSyncRead (~5 ms) instead of 51 per-register reads (~40 ms).
        # Same scaling, and it falls back to per-motor reads on failure.
        client = getattr(self._hand, "_motor_client", None)
        if hasattr(client, "read_pos_vel_cur_sync"):
            client.read_pos_vel_cur = client.read_pos_vel_cur_sync
            logger.info("Orca hand feedback: Feetech sync read")
        if not self._hand.calibrated:
            logger.warning(
                "Orca hand is NOT calibrated (%s): joint readings are unreliable, and "
                "real mode will run calibration first (motors sweep to their limits)",
                self.config.calibration_path,
            )

    def read_deg(self) -> dict[str, float]:
        return dict(self._hand.get_joint_position().as_dict())

    def enable(self) -> None:
        self._hand.init_joints()  # torque on, calibrate if needed, move to neutral
        self._enabled = True
        logger.warning("Orca hand torque ENABLED")

    def send_deg(self, positions: object, num_steps: int = 1) -> None:
        self._hand.set_joint_positions(positions, num_steps=num_steps)

    def close(self) -> None:
        try:
            if self._enabled:
                self._hand.set_zero_position()
                self._hand.disable_torque()
            self._hand.disconnect()
        except Exception:
            logger.exception("Orca hand close failed")


class NeroOutput:
    """Mode-aware Nero link: feedback cache plus rate/tracking-limited sending."""

    def __init__(self, mode: str, device: NeroDevice | None, speed_percent: int) -> None:
        if mode not in OUTPUT_MODES:
            raise ValueError(f"nero output must be one of {OUTPUT_MODES}, got {mode!r}")
        if mode != "sim" and device is None:
            raise ValueError(f"nero output {mode!r} needs a device")
        self.mode = mode
        self._device = device
        self._speed_percent = int(speed_percent)
        self._lo = np.array([spec["sim_lower"] for spec in JOINTS], dtype=np.float64)
        self._hi = np.array([spec["sim_upper"] for spec in JOINTS], dtype=np.float64)
        self._q: np.ndarray | None = None
        self._stamp = 0.0
        self._last_sent: np.ndarray | None = None
        self._last_send_time: float | None = None
        self._hold_reason = ""

    @property
    def hardware(self) -> bool:
        return self.mode != "sim"

    def connect(self) -> None:
        if not self.hardware:
            return
        assert self._device is not None
        self._device.connect()
        self.refresh()
        if self.mode == "real":
            self._device.enable(self._speed_percent)

    def refresh(self) -> np.ndarray | None:
        if not self.hardware:
            return None
        assert self._device is not None
        sample = self._device.read_q()
        if sample is not None:
            self._q, self._stamp = sample
        return self._q

    @property
    def q(self) -> np.ndarray | None:
        return None if self._q is None else self._q.copy()

    def feedback_fresh(self) -> bool:
        return self._q is not None and time.monotonic() - self._stamp <= NERO_FEEDBACK_TIMEOUT

    def move_home(self, q_home: np.ndarray | None = None) -> None:
        """Blocking joint move to rest (real mode only)."""
        if self.mode != "real":
            return
        assert self._device is not None
        target = np.clip(np.asarray(REST_QPOS if q_home is None else q_home), self._lo, self._hi)
        logger.warning("Nero moving to rest pose at %d%% speed", self._speed_percent)
        self._device.send_q(target)
        deadline = time.monotonic() + NERO_HOME_TIMEOUT
        while time.monotonic() < deadline:
            q = self.refresh()
            if q is not None and float(np.max(np.abs(q - target))) < NERO_HOME_TOLERANCE:
                break
            time.sleep(0.05)
        else:
            logger.error("Nero did not reach rest within %.0fs", NERO_HOME_TIMEOUT)
        self._last_sent = target.copy()
        self._last_send_time = time.monotonic()

    def send(self, q_cmd: np.ndarray) -> np.ndarray | None:
        """Send a clipped, rate-limited command in real mode. Returns what was sent."""
        if self.mode != "real":
            return None
        assert self._device is not None
        q = self.refresh()
        if not self.feedback_fresh() or q is None:
            return self._hold("stale Nero joint feedback")
        target = np.clip(np.asarray(q_cmd, dtype=np.float64), self._lo, self._hi)
        now = time.monotonic()
        base = self._last_sent if self._last_sent is not None else q
        dt = 0.1 if self._last_send_time is None else min(now - self._last_send_time, 0.2)
        step = np.clip(target - base, -NERO_MAX_JOINT_SPEED * dt, NERO_MAX_JOINT_SPEED * dt)
        target = base + step
        err = float(np.max(np.abs(target - q)))
        if err > NERO_MAX_TRACKING_ERROR:
            # base may be stale (e.g. an unreached move_home target); re-anchor on
            # the arm's actual position so the next call steps from where it
            # really is instead of holding forever against a gap that can
            # never close (base was frozen and never advances while held).
            self._last_sent = None
            return self._hold(f"Nero tracking error {np.degrees(err):.1f} deg")
        self._device.send_q(target)
        self._last_sent = target
        self._last_send_time = now
        self._hold_reason = ""
        return target

    def _hold(self, reason: str) -> None:
        if reason != self._hold_reason:
            logger.warning("Nero command held: %s", reason)
            self._hold_reason = reason
        return None

    def close(self) -> None:
        if self._device is not None and self.hardware:
            self._device.close()


class OrcaOutput:
    """Mode-aware Orca link: feedback cache plus sending in real mode."""

    def __init__(self, mode: str, device: OrcaDevice | None) -> None:
        if mode not in OUTPUT_MODES:
            raise ValueError(f"orca output must be one of {OUTPUT_MODES}, got {mode!r}")
        if mode != "sim" and device is None:
            raise ValueError(f"orca output {mode!r} needs a device")
        self.mode = mode
        self._device = device
        self._deg: dict[str, float] | None = None

    @property
    def hardware(self) -> bool:
        return self.mode != "sim"

    @property
    def config(self) -> object | None:
        return None if self._device is None else self._device.config

    def connect(self) -> None:
        if not self.hardware:
            return
        assert self._device is not None
        self._device.connect()
        if self.mode == "real":
            self._device.enable()
        self.refresh()

    def refresh(self) -> dict[str, float] | None:
        if not self.hardware:
            return None
        assert self._device is not None
        self._deg = self._device.read_deg()
        return self._deg

    @property
    def deg(self) -> dict[str, float] | None:
        return None if self._deg is None else dict(self._deg)

    @property
    def readback_issues(self) -> dict[str, dict]:
        """Per-joint diagnostics of the last reading from a validating driver (empty otherwise)."""
        return dict(getattr(self._device, "readback_issues", None) or {})

    def send(self, positions: object, num_steps: int = 1) -> None:
        if self.mode == "real":
            assert self._device is not None
            self._device.send_deg(positions, num_steps=num_steps)

    def close(self) -> None:
        if self._device is not None and self.hardware:
            self._device.close()


class ReadOnlyViolation(RuntimeError):
    """A read-only device was asked to write to the hardware bus."""


def _refuse(what: str):
    def refuse(*_a, **_k):
        raise ReadOnlyViolation(f"read-only: {what} refused")
    return refuse


def lock_can_writes(robot) -> None:
    """Block every CAN transmit of a pyAgxArm driver: its single send funnel (``comm.send``) and, once
    open, the python-can bus itself. Receiving (joint feedback) is untouched."""
    ctx = robot._ctx
    comm = ctx.get_comm() or ctx.init_comm()
    if comm is None:
        raise RuntimeError("pyAgxArm comm not available")
    comm.send = _refuse("CAN send")
    bus = getattr(comm, "send_bus", None)
    if bus is not None:
        bus.send = _refuse("CAN bus send")


FEETECH_READ_INSTRUCTIONS = frozenset({1, 2, 130})  # PING, READ, SYNC_READ


def lock_feetech_writes(port_handler) -> None:
    """Only Feetech PING / READ / SYNC_READ packets may leave the serial port; anything else (WRITE,
    REG_WRITE, ACTION, SYNC_WRITE, RESET, offset calibration, malformed) is refused before any byte
    is written. Applied at the port, so it holds for every orca_core / SDK call path."""
    write = port_handler.writePort

    def guarded(packet):
        pkt = bytes(packet)
        if len(pkt) < 5 or pkt[0] != 0xFF or pkt[1] != 0xFF or pkt[4] not in FEETECH_READ_INSTRUCTIONS:
            raise ReadOnlyViolation(f"read-only: Feetech packet {pkt[:6].hex()} refused")
        return write(packet)

    port_handler.writePort = guarded


def _strict_feetech_positions(client) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Present positions by per-motor READ; a failed read is NaN (the SDK's own read leaves 0 and only
    logs, which would look like a valid pose). Velocity / current are not read (zeros)."""
    from orca_core.hardware.feetech import COMM_SUCCESS, SMS_STS_PRESENT_POSITION_L

    n = len(client.motor_ids)
    pos = np.full(n, np.nan, dtype=np.float64)
    ticks: list[int | None] = [None] * n  # signed integer ticks of this READ (None = no response)
    for i, motor_id in enumerate(client.motor_ids):
        raw, result, error = client.packet_handler.read2ByteTxRx(motor_id, SMS_STS_PRESENT_POSITION_L)
        if result == COMM_SUCCESS and error == 0:
            ticks[i] = int(client._normalize_position(client.packet_handler.scs_tohost(raw, 15)))
            pos[i] = ticks[i] * client.pos_scale
    client.last_position_ticks = ticks  # evidence: the integers behind ``pos``, same READ
    client.position_reads = getattr(client, "position_reads", 0) + 1
    return pos, np.zeros(n), np.zeros(n)


# A valid Orca reading lies inside the calibrated motor limits and the joint ROM themselves. The only
# tolerance is representation error, not a margin: calibration.yaml stores limits as float32 (a tick
# multiple is off by at most half a float32 ulp below 8 rad = 4.8e-7 rad; measured max 2.3e-7), while
# readings are float64 ticks * 2pi/4096 (1 tick = 1.5e-3 rad). 1e-4 deg of joint is ~1.4e-6 rad of motor
# at the smallest ratio (0.0143 rad/deg), i.e. < 0.001 tick. Nothing is clamped.
ORCA_MOTOR_LIMIT_EPS_RAD = 5e-7
ORCA_JOINT_ROM_EPS_DEG = 1e-4
# Diagnostics only: an INVALID reading within this many joint degrees of the range is labelled
# "just outside" (e.g. a finger resting slightly past its calibrated stop); it is still INVALID.
ORCA_NEAR_RANGE_DEG = 5.0
FEETECH_TICKS_PER_RAD = 4096 / (2.0 * np.pi)


def orca_readback_issues(hand, motor_pos, joint_deg: dict) -> dict:
    """Why each joint of one Orca reading is not a valid real pose, keyed by joint name.

    ``hand``: the orca_core ``OrcaHand`` whose ``_motor_to_joint_pos`` produced ``joint_deg`` from
    ``motor_pos`` (rad, ordered by ``config.motor_ids``; NaN = failed read). The SDK subtracts the
    ±2π wrap it chose once and converts without re-checking the range, so a wrap that does not bring
    the motor back into its calibrated limits still yields a finite, wrong joint angle. Each entry
    keeps the motor/joint ids, raw and corrected values, limits and the reason."""
    cfg = hand.config
    wraps = hand._wrap_offsets_dict or {}
    issues = {}
    for idx, motor_id in enumerate(cfg.motor_ids):
        joint = cfg.motor_to_joint_dict.get(motor_id)
        lo, hi = hand.motor_limits_dict[motor_id]
        ratio = hand.calibration.joint_to_motor_ratios_dict.get(motor_id)
        raw = float(motor_pos[idx])
        wrap = float(wraps.get(motor_id, 0.0))
        value = joint_deg.get(joint)
        rom = cfg.joint_roms_dict.get(joint)
        info = {
            "joint": joint, "motor_id": motor_id, "raw_rad": raw,
            "raw_ticks": raw * FEETECH_TICKS_PER_RAD if np.isfinite(raw) else None,
            "wrap_rad": wrap, "corrected_rad": raw - wrap, "motor_limits_rad": (lo, hi),
            "ratio_rad_per_deg": ratio, "joint_deg": value, "joint_rom_deg": rom,
            "inverted": bool(cfg.joint_inversion_dict.get(joint, False)),
        }
        excess_deg = None  # how far outside the range (joint degrees), for the diagnostics
        if not np.isfinite(raw):
            reason = "no position reading (communication failure)"
        elif lo is None or hi is None or not ratio:
            reason = "motor not calibrated"
        elif not (lo - ORCA_MOTOR_LIMIT_EPS_RAD <= raw - wrap <= hi + ORCA_MOTOR_LIMIT_EPS_RAD):
            over = lo - (raw - wrap) if raw - wrap < lo else (raw - wrap) - hi
            excess_deg = over / abs(ratio)
            reason = (f"motor outside calibrated range after SDK wrap {wrap:+.4f} rad: "
                      f"{raw - wrap:.4f} not in [{lo:.4f}, {hi:.4f}] "
                      f"(by {over * FEETECH_TICKS_PER_RAD:.1f} ticks = {excess_deg:.2f} joint deg)")
        elif value is None or not np.isfinite(float(value)):
            reason = "joint value not finite"
        elif rom is None or not (rom[0] - ORCA_JOINT_ROM_EPS_DEG <= float(value) <= rom[1] + ORCA_JOINT_ROM_EPS_DEG):
            v = float(value)
            excess_deg = None if rom is None else (rom[0] - v if v < rom[0] else v - rom[1])
            reason = f"joint {v:.3f} deg outside range {rom}"
        else:
            continue
        info["excess_deg"] = excess_deg
        info["near_range"] = excess_deg is not None and excess_deg <= ORCA_NEAR_RANGE_DEG
        if info["near_range"]:
            reason += " [just outside: still INVALID]"
        info["reason"] = reason
        info["kind"] = "comm" if reason.startswith("no position") else "range"
        issues[joint] = info
    return issues


def _finite_or_none(value) -> float | None:
    return float(value) if value is not None and np.isfinite(float(value)) else None


def orca_sample(hand, seq: int, t_start: float, t_read: float, t_wall: float, ticks, motor_pos, sdk_deg: dict,
                published_deg: dict, issues: dict, bus_reads: int) -> dict:
    """One reading as evidence, every motor kept apart: response (signed integer tick, or missing),
    SDK wrap and corrected motor value, the SDK joint conversion, the published value (missing when
    INVALID) and the reason. Missing values are ``None``. ``t_*`` are ``time.monotonic()`` (start of
    the reading, after the position READ) and ``time.time()`` at the start."""
    cfg = hand.config
    wraps = hand._wrap_offsets_dict or {}
    motors = []
    for idx, motor_id in enumerate(cfg.motor_ids):
        joint = cfg.motor_to_joint_dict.get(motor_id)
        tick = ticks[idx] if idx < len(ticks) else None
        raw = float(motor_pos[idx])
        wrap = float(wraps.get(motor_id, 0.0))
        lo, hi = hand.motor_limits_dict[motor_id]
        info = issues.get(joint)
        motors.append({
            "motor_id": int(motor_id), "joint": joint,
            "response": tick is not None,
            "tick": tick,  # signed integer (scs_tohost bit 15), 4096 per turn
            "raw_rad": _finite_or_none(raw),
            "wrap_rad": wrap, "corrected_rad": _finite_or_none(raw - wrap),
            "motor_limits_rad": [lo, hi], "joint_rom_deg": list(cfg.joint_roms_dict.get(joint) or []),
            "sdk_joint_deg": _finite_or_none(sdk_deg.get(joint)),
            "published_deg": _finite_or_none(published_deg.get(joint)),
            "valid": info is None,
            "kind": None if info is None else info["kind"],
            "reason": None if info is None else info["reason"],
        })
    return {"seq": seq, "t_mono_start": t_start, "t_mono_read": t_read, "t_wall_start": t_wall,
            "bus_reads": bus_reads, "valid": not issues, "motors": motors}


def format_orca_issue(info: dict) -> str:
    lo, hi = info["motor_limits_rad"]
    ticks = "—" if info["raw_ticks"] is None else f"{info['raw_ticks']:.0f}"
    joint = info["joint_deg"]
    joint = "—" if joint is None or not np.isfinite(float(joint)) else f"{float(joint):.2f}"
    return (f"motor {info['motor_id']} / {info['joint']}: raw {info['raw_rad']:.4f} rad ({ticks} ticks), "
            f"wrap {info['wrap_rad']:+.4f}, corrected {info['corrected_rad']:.4f}, limits "
            f"[{lo}, {hi}], joint {joint} deg, range {info['joint_rom_deg']} -> INVALID: {info['reason']}")


class ReadOnlyAgxNero(PyAgxNero):
    """Nero for shadow / mirror (H1, H2): CAN transmit is blocked in the SDK before connecting, so no
    enable, mode, speed or motion frame can be sent; joint feedback is read as usual."""

    def connect(self) -> None:
        robot = self._create_robot()
        lock_can_writes(robot)
        self._robot = robot  # close() can disconnect after a partial connect
        robot.connect()
        lock_can_writes(robot)  # the bus exists now
        deadline = time.monotonic() + NERO_CONNECT_TIMEOUT
        while self.read_q() is None:
            if time.monotonic() > deadline:
                raise RuntimeError(f"no Nero joint feedback on {self._interface}:{self._channel} "
                                   f"within {NERO_CONNECT_TIMEOUT:.0f}s")
            time.sleep(0.05)
        logger.info("Nero connected READ-ONLY on %s:%s (CAN transmit blocked)", self._interface, self._channel)

    def enable(self, speed_percent: int) -> None:
        raise ReadOnlyViolation("read-only Nero: enable refused")

    def send_q(self, q: np.ndarray) -> None:
        raise ReadOnlyViolation("read-only Nero: send_q refused")

    def close(self) -> None:
        robot, self._robot = self._robot, None
        if robot is not None:
            try:
                robot.disconnect()  # stops the reader threads, closes the bus (no frame sent)
            except Exception:
                logger.exception("read-only Nero disconnect failed")


class ReadOnlyOrcaHand:
    """Orca hand for shadow / mirror (H1, H2), Feetech only. ``OrcaHand.connect`` is not used: its
    Feetech client writes the servo mode and enables torque on connect, may pick another port and
    rewrite config.yaml, and its disconnect / ``__del__`` / atexit hook disable torque. Here the port
    is opened directly with every non-read packet refused, positions are read with one sync read, and
    close only closes the port."""

    @staticmethod
    def check_config(model_path: str | None):
        """The hand config this driver accepts, checked without opening anything: Feetech, every
        motor's calibration limits present. Returns the ``OrcaHandConfig``; raises ReadOnlyViolation."""
        from orca_core import OrcaHandConfig
        from orca_core.calibration import CalibrationResult

        cfg = OrcaHandConfig.from_config_path(config_path=model_path)
        calib = CalibrationResult.from_calibration_path(cfg.calibration_path, cfg.motor_ids)
        if any(None in limits for limits in calib.motor_limits_dict.values()):
            # OrcaHand's constructor would rewrite calibration.yaml (calibrated: False)
            raise ReadOnlyViolation(f"Orca calibration incomplete ({cfg.calibration_path}): read-only refused")
        if cfg.motor_type != "feetech":
            raise ReadOnlyViolation(f"read-only Orca supports feetech only, got {cfg.motor_type!r} ({cfg.config_path})")
        return cfg

    def __init__(self, model_path: str | None = None) -> None:
        from unittest import mock

        from orca_core import OrcaHand
        from orca_core import hardware_hand

        self.check_config(model_path)
        with mock.patch.object(hardware_hand, "update_yaml", _refuse("orca_core config/calibration write")):
            self._hand = OrcaHand(model_path)
        self.config = self._hand.config
        self._client = None
        self.readback_issues: dict[str, dict] = {}  # joint -> diagnostics of the last reading
        self._reported: frozenset | None = None
        self.last_sample: dict | None = None  # 17-axis evidence of the last reading (``orca_sample``)
        self.on_sample = None  # optional callback(sample) after every reading, valid or not
        self._seq = 0
        # One reading at a time (control loop and viewer idle refresh both read): the SDK client is
        # attached to the shared OrcaHand only for the duration of a reading, so an unserialized
        # second reader's detach left the first one with _motor_client=None (H2 shadow). The lock
        # covers attach / read / conversion / detach / evidence (seq, last_sample, on_sample) and
        # close(). Lock order: callers may hold the sink lock; on_sample must not take the sink lock.
        self._io_lock = threading.Lock()

    def _open_port(self, port_handler) -> bool:
        return port_handler.openPort()

    def connect(self) -> None:
        if self.config.motor_type != "feetech":
            raise ReadOnlyViolation(f"read-only Orca supports feetech only, got {self.config.motor_type!r}")
        from orca_core.hardware.feetech import sms_sts
        from orca_core.hardware.feetech_client import FeetechClient

        client = FeetechClient(self.config.motor_ids, self.config.port, self.config.baudrate)
        FeetechClient.OPEN_CLIENTS.discard(client)  # no atexit disconnect (torque write)
        lock_feetech_writes(client.port_handler)
        client.port_handler.baudrate = client.baudrate
        if not self._open_port(client.port_handler):
            raise OSError(f"failed to open Orca port {client.port_name}")
        client.packet_handler = sms_sts(client.port_handler)
        client._connected = True
        client.read_pos_vel_cur = lambda c=client: _strict_feetech_positions(c)
        self._client = client
        if not self._hand.calibrated:
            logger.warning("Orca hand NOT calibrated: read-only joint readings are unreliable")
        logger.info("Orca hand connected READ-ONLY on %s (non-read packets blocked)", client.port_name)

    def read_deg(self) -> dict[str, float]:
        # The client is attached only while reading: otherwise OrcaHand.disconnect() / __del__ would
        # reach it and retry a (refused) torque-off forever (the SDK's set_torque_enabled retries=-1).
        with self._io_lock:
            return self._read_deg_locked()

    def _read_deg_locked(self) -> dict[str, float]:
        if self._client is None:
            raise RuntimeError("read-only Orca not connected")
        from orca_core import OrcaJointPositions

        self._seq += 1
        reads0 = getattr(self._client, "position_reads", 0)
        t_start, t_wall = time.monotonic(), time.time()
        self._hand._motor_client = self._client
        try:
            # = OrcaHand.get_joint_position(), with the motor reading kept for the validity check
            motor_pos = self._hand.get_motor_pos()
            ticks = list(getattr(self._client, "last_position_ticks", [None] * len(motor_pos)))
            t_read = time.monotonic()
            # (the first conversion also READs once more inside the SDK to choose the wrap offsets)
            deg = dict(OrcaJointPositions.from_dict(self._hand._motor_to_joint_pos(motor_pos)).as_dict())
        finally:
            self._hand._motor_client = None
        sdk_deg = dict(deg)
        issues = orca_readback_issues(self._hand, motor_pos, deg)
        for joint in issues:  # never published as a real pose: NaN is the invalid-joint value downstream
            deg[joint] = float("nan")
        self.readback_issues = issues
        self.last_sample = orca_sample(self._hand, self._seq, t_start, t_read, t_wall, ticks, motor_pos,
                                       sdk_deg, deg, issues,
                                       bus_reads=getattr(self._client, "position_reads", 0) - reads0)
        if self.on_sample is not None:
            self.on_sample(self.last_sample)
        key = frozenset((joint, info["kind"]) for joint, info in issues.items())
        if key != self._reported:
            self._reported = key
            for info in issues.values():
                logger.warning("Orca readback %s", format_orca_issue(info))
            if not issues:
                logger.info("Orca readback valid on all %d joints", len(deg))
        return deg

    def enable(self) -> None:
        raise ReadOnlyViolation("read-only Orca: enable refused")

    def send_deg(self, positions: object, num_steps: int = 1) -> None:
        raise ReadOnlyViolation("read-only Orca: send_deg refused")

    def close(self) -> None:
        with self._io_lock:  # waits for a reading in progress: never closes the port under it
            client, self._client = self._client, None
            self._hand._motor_client = None  # OrcaHand.__del__ -> disconnect() stays a no-op
        if client is not None:
            client._connected = False
            try:
                client.port_handler.closePort()
            except Exception:
                logger.exception("Orca read-only port close failed")


class FakeNero:
    """In-memory Nero for checks: state moves to the last command at a fixed speed."""

    def __init__(self, q0: np.ndarray | None = None) -> None:
        self.q = np.array(REST_QPOS if q0 is None else q0, dtype=np.float64)
        self.enabled = False
        self.sent: list[np.ndarray] = []

    def connect(self) -> None:
        pass

    def read_q(self) -> tuple[np.ndarray, float] | None:
        if self.sent:
            self.q = self.q + np.clip(self.sent[-1] - self.q, -0.05, 0.05)
        return self.q.copy(), time.monotonic()

    def enable(self, speed_percent: int) -> None:
        self.enabled = True

    def send_q(self, q: np.ndarray) -> None:
        if not self.enabled:
            raise RuntimeError("FakeNero: command sent while disabled")
        self.sent.append(np.asarray(q, dtype=np.float64).copy())

    def close(self) -> None:
        pass


class FakeOrca:
    """In-memory Orca hand for checks."""

    def __init__(self, config: object, deg: dict[str, float]) -> None:
        self.config = config
        self.deg = dict(deg)
        self.enabled = False
        self.sent: list[dict[str, float]] = []

    def connect(self) -> None:
        pass

    def read_deg(self) -> dict[str, float]:
        return dict(self.deg)

    def enable(self) -> None:
        self.enabled = True

    def send_deg(self, positions: object, num_steps: int = 1) -> None:
        if not self.enabled:
            raise RuntimeError("FakeOrca: command sent while torque is off")
        data = dict(getattr(positions, "data", positions))
        self.sent.append(data)
        self.deg.update({k: float(v) for k, v in data.items() if v is not None})

    def close(self) -> None:
        pass
