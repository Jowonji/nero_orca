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
ORCA_CLOSE_WAIT_S = 5.0  # close() waits this long for a hand send in progress


class OrcaSendBlocked(RuntimeError):
    """A hand goal write was refused because the hand output is blocked (stop, fault, close)."""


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
        self._closed = False  # released: torque off confirmed by the SDK call and the host port closed
        self._close_requested = False  # close() started: no goal set except close()'s own zero move
        self._zero_move_active = False  # close() is running its (Baseline) zero move, holding _tx_lock
        self._motion_blocked: str | None = None  # latched by block_motion(): no further goal set
        # Release state (close()): OPEN → RELEASED, or WAIT_TIMEOUT / BUS_BUSY / CLEANUP_FAILED with
        # ``close_reason``. Never back to OPEN: no reconnect, no goal. Host (port) and SDK results are
        # reported separately; the device's real torque / pose is never inferred from them.
        self.release_state = "OPEN"
        self.close_reason: str | None = None
        self._release_attempted = False  # close() was called before (only the first may zero-move)
        self._torque_off_done = False  # SDK disable_torque() returned (every motor acknowledged)
        # SDK disconnect reported success with the host port closed. Only this confirms the cleanup: a
        # host port the SDK closed before reporting a failure is not a confirmed release.
        self._disconnect_confirmed = False
        # Readback: one strict sample = (degrees with failed / invalid joints NaN, issues by joint).
        self.readback_issues: dict[str, dict] = {}
        self._reported: frozenset | None = None
        # Transport boundary. The SDK prepares a goal (joint → motor conversion, wrap offsets) and then
        # enters ``_set_motor_pos``, which writes one goal set (Feetech: one packet per motor) under the
        # SDK motor lock; every joint-space move (sends, each waypoint, neutral / zero moves,
        # calibration steps) goes through it. The latch is checked under ``_tx_lock`` at that entry, so
        # a stop that completed before a goal set entered the transport always refuses it, however far
        # its preparation had gone. close() holds the same lock, then the SDK motor lock (reads too).
        # Lock order: (OrcaOutput send lock →) _tx_lock → SDK motor lock; the SDK never calls
        # ``_set_motor_pos`` while holding its motor lock.
        self._tx_lock = threading.RLock()  # re-entrant: close()'s zero move enters the transport
        sdk_tx = self._hand._set_motor_pos

        def guarded_tx(*args, **kwargs):
            with self._tx_lock:
                if self._closed or (self._close_requested and not self._zero_move_active):
                    raise OrcaSendBlocked("Orca hand closing: goal set not written")
                if self._motion_blocked is not None:
                    raise OrcaSendBlocked(f"Orca motion blocked ({self._motion_blocked}): goal set not written")
                return sdk_tx(*args, **kwargs)

        self._hand._set_motor_pos = guarded_tx

    def block_motion(self, reason: str) -> None:
        """Latch: no goal set enters the transport after this returns (sends, remaining waypoints, the
        close-time zero move). A goal set already in the transport completes. No lock, no logging:
        safe from a signal handler. Torque is not changed here."""
        if self._motion_blocked is None:
            self._motion_blocked = str(reason)

    def request_close(self) -> None:
        """close() is coming: from now no goal set enters the transport (except close()'s own Baseline
        zero move) and no reading starts. Attribute write only."""
        self._close_requested = True

    def connect(self) -> None:
        ok, message = self._hand.connect()
        if not ok:
            raise RuntimeError(f"Orca hand failed to connect: {message}")
        logger.info("Orca hand connected (%s)", message)
        client = getattr(self._hand, "_motor_client", None)
        if not (hasattr(client, "packet_handler") and hasattr(client, "motor_ids")):
            raise RuntimeError(f"Orca real feedback needs the Feetech strict reader; client {type(client).__name__} "
                               "not supported")
        # Every SDK position read (feedback, waypoint start, wrap offsets) goes through the strict
        # per-motor READ: a failed motor is NaN. The SDK's own reads leave 0 for a failed motor (a
        # finite, wrong angle), and aliasing read_pos_vel_cur to its sync read made the sync read's
        # failure fallback call itself. Positions only (velocity / current are zeros, unused here).
        client.read_pos_vel_cur = lambda c=client: _strict_feetech_positions(c)
        logger.info("Orca hand feedback: strict per-motor reads (failed motor = invalid)")
        if not self._hand.calibrated:
            logger.warning(
                "Orca hand is NOT calibrated (%s): joint readings are unreliable, and "
                "real mode will run calibration first (motors sweep to their limits)",
                self.config.calibration_path,
            )

    def read_sample(self) -> tuple[dict[str, float], dict[str, dict]]:
        """One strict reading: (degrees by joint, issues by joint) of the same READ. A joint whose motor
        did not answer, is outside its calibrated range after the SDK wrap, or is not finite is NaN in
        the degrees and explained in the issues; a valid reading (0 included) is kept as read."""
        if self._close_requested or self._closed:
            raise RuntimeError("Orca hand closing: not read")
        from orca_core import OrcaJointPositions

        with self._hand._motor_lock:  # = get_joint_position(), keeping the motor reading
            motor_pos = np.asarray(self._hand.get_motor_pos(), dtype=np.float64)
            deg = dict(OrcaJointPositions.from_dict(self._hand._motor_to_joint_pos(motor_pos)).as_dict())
        issues = orca_readback_issues(self._hand, motor_pos, deg)
        for joint in issues:  # never published as a real pose
            deg[joint] = float("nan")
        for joint in self.config.joint_ids:  # a joint the reading did not produce at all
            if joint not in deg:
                deg[joint] = float("nan")
                issues[joint] = {"joint": joint, "kind": "comm", "reason": "joint missing from the reading"}
        self.readback_issues = issues
        key = frozenset((joint, info["kind"]) for joint, info in issues.items())
        if key != self._reported:
            self._reported = key
            for info in issues.values():
                logger.warning("Orca readback %s", info.get("reason") if "motor_id" not in info
                               else format_orca_issue(info))
            if not issues:
                logger.info("Orca readback valid on all %d joints", len(deg))
        return deg, issues

    def read_deg(self) -> dict[str, float]:
        return self.read_sample()[0]

    def enable(self) -> None:
        self._hand.init_joints()  # torque on, calibrate if needed, move to neutral
        self._enabled = True
        logger.warning("Orca hand torque ENABLED")

    def send_deg(self, positions: object, num_steps: int = 1) -> None:
        if self._closed or self._close_requested or self._motion_blocked is not None:  # early refusal
            raise OrcaSendBlocked(f"Orca motion blocked ({self._motion_blocked or 'closing'}): send refused")
        self._hand.set_joint_positions(positions, num_steps=num_steps)

    def _host_port_open(self, client) -> bool | None:
        """Host side only: is the serial port still open (None: cannot tell)."""
        ph = getattr(client, "port_handler", None)
        if ph is None:
            return None
        ser = getattr(ph, "ser", None)
        return bool(getattr(ph, "is_open", False)) or bool(ser is not None and getattr(ser, "is_open", False))

    def _fail(self, state: str, reason: str) -> bool:
        self.release_state, self.close_reason = state, reason
        logger.error("Orca close INCOMPLETE (%s): %s", state, reason)
        return False

    def close(self, timeout: float | None = None, zero_move: bool = True) -> bool:
        """Release the hand: (Baseline, first attempt, not stopped) zero move, SDK torque off,
        SDK disconnect, owning the transport and the SDK I/O lock (no read or goal set overlaps).

        True only once released: the SDK torque off returned, the SDK disconnect reported success
        and the host port is closed. Otherwise False with ``release_state`` / ``close_reason`` kept
        until a later call succeeds:

        - WAIT_TIMEOUT: a goal set or a reading still held a lock after ``timeout``; nothing touched.
        - BUS_BUSY: the port is marked in use outside any call (stuck after an exception); no I/O.
        - CLEANUP_FAILED: an SDK step raised, reported failure or left the host port open.

        Calling again repeats only the steps not yet confirmed (torque off, then disconnect), never
        a zero move, a goal or a reconnect. The device's real torque / pose stays unconfirmed in
        every case, and an SDK call that never returns (its torque off retries forever) is not
        bounded by ``timeout``. ``zero_move=False``: the caller's close request is not its first
        (e.g. ``OrcaOutput`` timed out before reaching here): no zero move on this call either."""
        if self._closed:
            return True
        self._close_requested = True
        # only the very first close request may run the zero move, never a retry
        first = zero_move and not self._release_attempted
        self._release_attempted = True
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)

        def left() -> float:
            return -1 if deadline is None else max(0.0, deadline - time.monotonic())

        if not self._tx_lock.acquire(timeout=left()):
            return self._fail("WAIT_TIMEOUT", "a goal set still in the transport: nothing released "
                                              "(host port open, torque not switched off by this process)")
        try:
            if self._closed:
                return True
            if not self._hand._motor_lock.acquire(timeout=left()):
                return self._fail("WAIT_TIMEOUT", "an SDK read / write still holds the bus: nothing released "
                                                  "(host port open, torque not switched off by this process)")
            try:
                return self._release_locked(first)
            finally:
                self._hand._motor_lock.release()
        finally:
            self._tx_lock.release()

    def _release_locked(self, first: bool) -> bool:
        client = getattr(self._hand, "_motor_client", None)
        if client is None:  # never connected (or the SDK dropped it on a failed connect)
            self._closed, self.release_state, self.close_reason = True, "RELEASED", None
            return True

        def busy() -> bool:
            ph = getattr(client, "port_handler", None)
            return bool(getattr(ph, "is_using", False))

        if busy():
            return self._fail("BUS_BUSY", "serial port marked in use outside any call (stuck after an "
                                          f"exception?): no I/O; host port_open={self._host_port_open(client)}, "
                                          "device state unknown")
        if self._enabled and first and self._motion_blocked is None:
            self._zero_move_active = True  # Baseline teardown only: never after a stop / fault / failure
            try:
                self._hand.set_zero_position()
            except OrcaSendBlocked:  # stopped during the zero move: no further waypoint
                pass
            except Exception as exc:
                logger.exception("Orca close: zero move failed")
                return self._fail("CLEANUP_FAILED", f"zero move raised {exc!r}: torque not switched off; "
                                                    f"host port_open={self._host_port_open(client)}, device "
                                                    "state unknown")
            finally:
                self._zero_move_active = False
        elif self._enabled and first:
            logger.warning("Orca close: no zero move (motion blocked: %s); torque released at the current pose",
                           self._motion_blocked)
        if self._enabled and not self._torque_off_done:
            if busy():
                return self._fail("BUS_BUSY", "serial port in use after the zero move: no torque off; host "
                                              f"port_open={self._host_port_open(client)}, device state unknown")
            try:
                self._hand.disable_torque()
            except Exception as exc:
                logger.exception("Orca close: SDK torque off failed")
                return self._fail("CLEANUP_FAILED", f"SDK torque off raised {exc!r}: not confirmed; host "
                                                    f"port_open={self._host_port_open(client)}, device state "
                                                    "unknown")
            self._torque_off_done = True  # SDK: every motor acknowledged (it retries until they do)
        if not self._disconnect_confirmed:  # repeated until the SDK confirms, even with the host port closed
            if busy():
                return self._fail("BUS_BUSY", "serial port in use: disconnect not attempted; host "
                                              f"port_open={self._host_port_open(client)}, device state unknown")
            try:
                result = self._hand.disconnect()
            except Exception as exc:  # the SDK converts its own exceptions; anything else lands here
                result = (False, repr(exc))
            ok, message = (result if isinstance(result, tuple) and len(result) == 2
                           else (False, f"unexpected SDK disconnect result {result!r}"))
            port_open = self._host_port_open(client)
            if not ok or port_open is not False or getattr(client, "_connected", False):
                torque = "torque off acknowledged by SDK" if self._torque_off_done else "torque not confirmed"
                return self._fail("CLEANUP_FAILED", f"SDK disconnect returned ({ok}, {message!r}); host "
                                                    f"port_open={port_open}; {torque}; device state unknown")
            self._disconnect_confirmed = True
        self._closed, self.release_state, self.close_reason = True, "RELEASED", None
        logger.info("Orca hand released (SDK torque off returned, host port closed; device state not read back)")
        return True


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
        # The last reading as one value: (degrees, issues of that same reading). Readers on two threads
        # (control loop, viewer) each replace it whole, so degrees and validity never mix samples.
        self._sample: tuple[dict[str, float], dict[str, dict]] | None = None
        # Final send boundary: every hand command passes send(); block_sends() latches it closed.
        self._send_lock = threading.Lock()
        self._blocked: str | None = None
        self._closing = False  # close() started: no new send (a Baseline close keeps its zero move)
        self._closed = False
        self.close_incomplete: str | None = None  # why close() has not released the hand (first reason kept)
        self._close_calls = 0  # close() requests; only the first may lead to the device's zero move
        self._first_close_failure: str | None = None
        self._outer_timeout = False  # the last close() timed out on the send lock (device not reached)
        self.send_counts = {"attempts": 0, "refused": 0, "device_sends": 0, "interrupted": 0}

    @property
    def hardware(self) -> bool:
        return self.mode != "sim"

    @property
    def send_blocked(self) -> str | None:
        """Why hand commands are refused (None while sends are allowed)."""
        return self._blocked

    def block_sends(self, reason: str, wait: bool = True, timeout: float | None = None) -> bool:
        """Latch the hand output closed (never reopened). After this returns no send starts and no
        goal set enters the device transport (a send still preparing is refused at the transport
        entry); only a goal set already in the transport completes. The device also skips its
        close-time zero move. ``wait``: also return only once a send in progress has returned (False on
        timeout); never used from callbacks. ``wait=False`` takes no lock and does not log (signal
        handler, viewer thread). Torque is unchanged."""
        if self._blocked is None:
            self._blocked = str(reason)
        block = getattr(self._device, "block_motion", None)
        if block is not None:
            block(self._blocked)
        if not wait:
            return True
        if not self._send_lock.acquire(timeout=-1 if timeout is None else timeout):
            return False
        self._send_lock.release()
        return True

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

    def read_sample(self) -> tuple[dict[str, float], dict[str, dict]] | None:
        """Read the hand now: (degrees, issues) of this one reading, also kept as the last sample.
        Validating drivers report failed / invalid joints as NaN plus an issue; others: no issues."""
        if not self.hardware:
            return None
        assert self._device is not None
        read = getattr(self._device, "read_sample", None)
        if read is not None:  # OrcaCoreHand: degrees and issues of the same reading
            deg, issues = read()
        else:  # read-only / fake drivers: an invalid joint is NaN in this reading; their issues are kept
            deg = self._device.read_deg()  # as reported (a reported issue is never dropped: conservative)
            issues = getattr(self._device, "readback_issues", None) or {}
        sample = (dict(deg), dict(issues))
        self._sample = sample
        return dict(sample[0]), dict(sample[1])

    def refresh(self) -> dict[str, float] | None:
        sample = self.read_sample()
        return None if sample is None else sample[0]

    @property
    def deg(self) -> dict[str, float] | None:
        sample = self._sample
        return None if sample is None else dict(sample[0])

    @property
    def readback_issues(self) -> dict[str, dict]:
        """Per-joint diagnostics of the last reading (same sample as ``deg``; empty if none)."""
        sample = self._sample
        return {} if sample is None else dict(sample[1])

    def send(self, positions: object, num_steps: int = 1) -> bool:
        """Send one hand command in real mode. False: refused (blocked) or stopped mid-move."""
        with self._send_lock:
            self.send_counts["attempts"] += 1
            if self._blocked is not None or self._closing:
                self.send_counts["refused"] += 1
                return False
            if self.mode != "real":
                return True
            assert self._device is not None
            try:
                self._device.send_deg(positions, num_steps=num_steps)
            except OrcaSendBlocked:  # blocked while this send was in progress
                self.send_counts["interrupted"] += 1
                return False
            self.send_counts["device_sends"] += 1
            return True

    def begin_close(self) -> None:
        """Close requested: no new send from now on, and the device refuses further goal sets except
        its own close-time zero move (Baseline). Attribute writes only; no lock."""
        self._closing = True
        request = getattr(self._device, "request_close", None)
        if request is not None:
            request()

    @property
    def release_state(self) -> str:
        if self._closed or self._device is None or not self.hardware:
            return "RELEASED"
        state = getattr(self._device, "release_state", "OPEN")
        if state == "OPEN" and self._outer_timeout:
            return "WAIT_TIMEOUT"
        return state if state != "OPEN" or not self._closing else "CLOSE_REQUESTED"

    def _close_failed(self, reason: str) -> None:
        """Keep the first failure reason until a confirmed release; append the latest attempt's."""
        if self._first_close_failure is None:
            self._first_close_failure = reason
        first = self._first_close_failure
        self.close_incomplete = first if reason == first else f"{first}; latest attempt: {reason}"
        logger.error("Orca close INCOMPLETE: %s", self.close_incomplete)

    def close(self) -> bool:
        """Release the device, owning the send boundary: no new send from the start of close, and the
        device cleanup only after a send in progress returned. One budget (``ORCA_CLOSE_WAIT_S``) covers
        the send lock and the device's own waits. False: not released; ``close_incomplete`` keeps why
        until a later close() succeeds (only the unconfirmed steps are repeated, never a zero move)."""
        if self._device is None or not self.hardware or self._closed:
            return True
        self.begin_close()
        self._close_calls += 1
        first_request = self._close_calls == 1  # decided before any wait: a retry never zero-moves
        deadline = time.monotonic() + ORCA_CLOSE_WAIT_S
        if not self._send_lock.acquire(timeout=ORCA_CLOSE_WAIT_S):
            self._outer_timeout = True
            self._close_failed(f"a send still in progress after {ORCA_CLOSE_WAIT_S:.1f} s: hand not released "
                               "(host port open, torque not switched off by this process)")
            return False
        self._outer_timeout = False
        try:
            if isinstance(self._device, OrcaCoreHand):  # owns its transport and I/O lock: bounded waits
                ok = self._device.close(timeout=max(0.0, deadline - time.monotonic()), zero_move=first_request)
                reason = self._device.close_reason
            else:
                try:
                    ok, reason = self._device.close() is not False, "device close returned False"
                except Exception as exc:
                    logger.exception("Orca device close failed")
                    ok, reason = False, f"device close raised {exc!r}"
            if ok:  # confirmed release: only now is the failure cleared
                self._closed = True
                self.close_incomplete = None
                self._first_close_failure = None
            else:
                self._close_failed(reason or "device not released")
            return ok
        finally:
            self._send_lock.release()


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
