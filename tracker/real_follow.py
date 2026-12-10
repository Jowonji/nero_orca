#!/usr/bin/env python3
"""Tracker (+ Rokoko) teleop of the real Nero + Orca, with the initial hardware profile (H0).

Same pipeline as ``tracker.sim_follow --position-first`` (tracker → Nero ``wrist_axis`` IK, Rokoko →
Orca fingers + wrist), which stays MuJoCo-only and unchanged. This entry point adds what the real
robot needs (``docs/tracker-rokoko-real-robot-plan.md`` §3 A-D, decision 2026-12-04):

- Outputs ``--nero-output`` / ``--orca-output`` sim | shadow | real (default sim). ``real`` asks for
  a typed confirmation before anything connects. ``--diag-accept-state18`` with any hardware output
  is refused before connecting. Allowed (Nero/Orca): sim/sim, sim/shadow, shadow/shadow, real/shadow
  (Orca real is blocked; a hardware arm needs the hand's feedback). A hardware Orca needs
  ``--orca-model-path`` (a calibrated Feetech config, checked before connecting); it is connected
  first and must give a complete reading before the Nero is connected / enabled.
- Profile (fixed): joint speed <= 0.6 rad/s in the IK (= the output cap ``hardware.NERO_MAX_JOINT_SPEED``),
  EE speed <= 0.2 m/s, table guard at the *measured* table height ``--table-z-cm`` (required, no
  default: the simulation's z = 0 is not a measurement) with fingers +1 cm (no table contact) and the
  rest of the robot +3 cm, checked with the real hand (mirror) and with the commanded hand (the
  ghost: fingers + wrist): a hand command that would go lower below the line is held, status
  ``HAND-TABLE`` (H2-TABLE-CLEARANCE-01). During ``h`` the hand command in force is kept (no new
  glove target) and every home step is checked the same way: a step that would go lower under a
  line cancels the home move, the clutch stays open (H2-TABLE-CLEARANCE-HOME-02).
  Position-first only (rotation gain 0), ``--hand-home`` down30 / down45.
- Start: no home move. The command starts at the arm's joint feedback and the clutch is OPEN (the
  arm holds and ignores the tracker). ``c`` engages only when the arm sits inside the workspace box
  near the home orientation; otherwise press ``h`` first (joint-space return at 0.5 rad/s, refused
  when the straight joint path would take the robot below the table clearance). ``h`` leaves the
  clutch open.
- Inputs: tracker invalid → the arm holds, a valid sample re-anchors (1 s settle hold, ``arm_ik``).
  No glove command for >= 0.5 s → the hand holds its last command (fingers and wrist), status
  ``GLOVE HOLD``; the next glove command releases it. Stale Nero feedback → no IK step and no send,
  the input re-anchors when the feedback returns. Any exception in the control loop stops it: no
  further commands.

    PY=../orca_teleop/.venv/bin/python
    $PY -m tracker.real_follow --table-z-cm <measured> [--rokoko]                    # all sim (dry run)
    $PY -m tracker.real_follow --table-z-cm <measured> --nero-output shadow --orca-output shadow \
        --orca-model-path config/orcahand_right/config.yaml --rokoko
    # real outputs: only at an approved H3+ step (docs/tracker-rokoko-real-robot-plan.md §5)

Keys (this terminal): c clutch, r recenter, h home. Status once a second.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import queue
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from arm_ik import HAND_HOMES, RotationShaping, TableGuard, position_first_options
from hardware import NERO_MAX_JOINT_SPEED, OUTPUT_MODES
from rawfile import require_new
from tracker.arm_source import TrackerArmSource, check_state18_policy
from tracker.calibration import DEFAULT_CONFIG, TrackerCalibration
from tracker.sim_follow import (
    IK_TARGET,
    CommandPose,
    KeyCommands,
    OrcaWristFromGlove,
    TickLog,
    _default_urdf,
    walls,
    wrist_options,
)
from tracker.vut_client import DEFAULT_SOCKET, VutClient, state_label

logger = logging.getLogger(__name__)

# Initial hardware profile (approved 2026-12-04, D11). Fixed here, not CLI options.
REAL_MAX_JOINT_SPEED = 0.6  # rad/s, IK command cap
REAL_MAX_EE_SPEED = 0.2  # m/s
REAL_CLEARANCE = 0.03  # m above the table: arm links, palm, hand structure
REAL_FINGER_CLEARANCE = 0.01  # m above the table: finger segments (no contact)
GLOVE_HOLD_S = 0.5  # s without a glove command → hand hold
TABLE_Z_RANGE_M = (-0.30, 0.30)  # plausibility of --table-z-cm (base frame)
NERO_SPEED_DEFAULT = 10  # % (SDK joint-move speed)
NERO_SPEED_MAX = 20
ENGAGE_POS_TOL = 0.01  # m outside the workspace box still accepted for clutch engage
ENGAGE_ROT_TOL_DEG = 10.0  # hand orientation vs the home one for clutch engage
HOME_PATH_SAMPLES = 60
REAL_CONFIRM_WORD = "REAL"
CONTROL_HZ_RANGE = (5.0, 30.0)  # 5 Hz: hardware.NeroOutput / arm_ik clip dt at 0.2 s
FEEDBACK_RECOVERY_TOL = math.radians(1.0)  # arm moved more than this while feedback was stale → clutch opens
# Orca real output is blocked: orca_core enables torque on connect (goal register unknown), init_joints
# moves to neutral (and sweeps to calibrate when uncalibrated), close moves to zero and drops torque.
# A no-motion enable / hold / close procedure is not verified, so only sim / shadow (read-only) here.
ORCA_REAL_BLOCKED = True

assert REAL_MAX_JOINT_SPEED <= NERO_MAX_JOINT_SPEED


class PreflightError(ValueError):
    """A start condition failed before anything connected."""


def table_z_m(table_z_cm: float | None) -> float:
    """Measured table top in the base frame (m) from ``--table-z-cm``; refuses a missing value."""
    if table_z_cm is None:
        raise PreflightError(
            "--table-z-cm is required: the measured table top height in the Nero base frame "
            "(H1). The simulation's table z = 0 is not a measurement and is never used here.")
    z = float(table_z_cm) / 100.0
    if not math.isfinite(z) or not TABLE_Z_RANGE_M[0] <= z <= TABLE_Z_RANGE_M[1]:
        raise PreflightError(f"--table-z-cm {table_z_cm} outside the plausible range "
                             f"{TABLE_Z_RANGE_M[0] * 100:.0f}..{TABLE_Z_RANGE_M[1] * 100:.0f} cm")
    return z


def real_profile_options(table_z: float, home: str = "down30") -> dict:
    """NeroArmIK options: position-first (rotation gain 0) with the hardware speed and table limits."""
    table = TableGuard(z=float(table_z), clearance=REAL_CLEARANCE, finger_clearance=REAL_FINGER_CLEARANCE)
    opts = position_first_options(home, RotationShaping(gain=0.0), None, table)
    opts["max_ee_speed"] = REAL_MAX_EE_SPEED
    opts["max_joint_speed"] = REAL_MAX_JOINT_SPEED
    return opts


def check_outputs(nero_output: str, orca_output: str) -> None:
    for name, mode in (("nero", nero_output), ("orca", orca_output)):
        if mode not in OUTPUT_MODES:
            raise PreflightError(f"{name} output must be one of {OUTPUT_MODES}, got {mode!r}")
    if orca_output == "real" and ORCA_REAL_BLOCKED:
        raise PreflightError("--orca-output real is blocked: no verified no-motion Orca enable/close "
                             "(orca_core torque-on at connect, neutral/zero moves); use shadow")
    if nero_output != "sim" and orca_output == "sim":
        raise PreflightError("a hardware Nero needs --orca-output shadow: the table guard must see the "
                             "real hand's pose, not a simulated one")


def check_orca_model_path(orca_output: str, orca_model_path: str | None) -> None:
    """A hardware Orca needs an explicit, verified hand config (as ``mirror_real.py --orca-model-path``):
    the SDK's default model is not this hand. Checked by reading the files only."""
    if orca_output == "sim":
        return
    if not orca_model_path:
        raise PreflightError(f"--orca-model-path is required with --orca-output {orca_output} "
                             "(e.g. config/orcahand_right/config.yaml)")
    if not Path(orca_model_path).is_file():
        raise PreflightError(f"--orca-model-path: no such config file: {orca_model_path}")
    from hardware import ReadOnlyOrcaHand, ReadOnlyViolation

    try:
        ReadOnlyOrcaHand.check_config(orca_model_path)
    except ReadOnlyViolation as exc:
        raise PreflightError(f"--orca-model-path refused: {exc}") from exc
    except Exception as exc:  # unreadable / malformed config
        raise PreflightError(f"--orca-model-path unreadable ({type(exc).__name__}: {exc})") from exc


def preflight(nero_output: str, orca_output: str, table_z_cm: float | None, accept_state18: bool,
              nero_speed: int, control_hz: float = 15.0, orca_model_path: str | None = None) -> float:
    """Every check that must pass before anything connects; returns the table z (m)."""
    check_outputs(nero_output, orca_output)
    if not (math.isfinite(control_hz) and CONTROL_HZ_RANGE[0] <= control_hz <= CONTROL_HZ_RANGE[1]):
        raise PreflightError(f"--control-hz must be {CONTROL_HZ_RANGE[0]:g}..{CONTROL_HZ_RANGE[1]:g}, got {control_hz}")
    try:
        check_state18_policy(accept_state18, nero_output, orca_output)
    except ValueError as exc:
        raise PreflightError(f"--diag-accept-state18 is refused with hardware outputs: {exc}") from exc
    if not 1 <= int(nero_speed) <= NERO_SPEED_MAX:
        raise PreflightError(f"--nero-speed must be 1..{NERO_SPEED_MAX} %, got {nero_speed}")
    z = table_z_m(table_z_cm)
    check_orca_model_path(orca_output, orca_model_path)
    return z


def confirm_real(nero_output: str, orca_output: str, input_fn: Callable[[str], str] | None = None) -> bool:
    """Typed confirmation when any output is ``real``; True when nothing real is driven."""
    real = [n for n, m in (("Nero arm", nero_output), ("Orca hand", orca_output)) if m == "real"]
    if not real:
        return True
    if input_fn is None:
        input_fn = input  # looked up at call time
    print(f"REAL OUTPUT: {' and '.join(real)} will be enabled and driven. E-stop in reach, workspace clear.")
    try:
        answer = input_fn(f"type {REAL_CONFIRM_WORD} to continue: ")
    except EOFError:
        return False
    return answer.strip() == REAL_CONFIRM_WORD


def make_sink(nero_output: str, orca_output: str, table_z: float, home: str = "down30",
              nero_device=None, orca_device=None, nero_can: str = "can0", nero_speed: int = NERO_SPEED_DEFAULT,
              control_hz: float = 15.0, show_viewer: bool = False, orca_model_path: str | None = None):
    """The combined sink with the real profile, no home move on connect, the hand mirrored from its
    feedback and connected (with a complete first reading) before the arm (not connected yet).
    Shadow devices default to the SDK-level read-only drivers."""
    from combined_sink import SCENES, CombinedNeroOrcaSink

    check_outputs(nero_output, orca_output)
    if orca_device is None:
        check_orca_model_path(orca_output, orca_model_path)
    return CombinedNeroOrcaSink(
        control_hz=control_hz, show_viewer=show_viewer, nero_output=nero_output, orca_output=orca_output,
        nero_can=nero_can, nero_speed_percent=nero_speed, nero_device=nero_device, orca_device=orca_device,
        ik_target=IK_TARGET, arm_ik_options=real_profile_options(table_z, home), scene_xml=SCENES["default"],
        orca_model_path=orca_model_path, home_on_connect=False, kinematic_hand_mirror=True, hand_before_arm=True,
        command_hand_table_guard=True,
    )


def _rot_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(a @ b.T)) - 1.0) / 2.0))))


def engage_refusal(sink) -> str | None:
    """Why the clutch may not engage now (None = it may)."""
    ik = sink._arm_ik
    nero = sink._nero
    if nero.hardware and not nero.feedback_fresh():
        return "stale Nero feedback"
    if ik.homing:
        return "homing in progress"
    off = ik._target - ik._rest_ee
    outside = float(np.max(np.maximum(np.maximum(ik._clamp_lo - off, off - ik._clamp_hi), 0.0)))
    if outside > ENGAGE_POS_TOL:
        return f"arm {outside * 100:.1f} cm outside the workspace box: press h (home) first"
    rot = _rot_deg(ik._rot_target, ik._rest_rot)
    if rot > ENGAGE_ROT_TOL_DEG:
        return f"hand {rot:.0f} deg from the home orientation: press h (home) first"
    return None


def home_path_refusal(sink, samples: int = HOME_PATH_SAMPLES) -> str | None:
    """Why ``h`` may not run now: the straight joint path from the command to home would take a
    protected part below the table clearance (or the fingers below theirs) lower than it is now,
    with the real hand (mirror) or with the hand command in force (the ghost)."""
    import mujoco

    ik = sink._arm_ik
    table = ik._table
    nero = sink._nero
    if nero.hardware:
        if not nero.feedback_fresh():
            return "stale Nero feedback"
        sink._adopt_nero_feedback()  # path and homing start where the arm really is
        nero._last_sent = None
    with sink._lock:
        fk = mujoco.MjData(sink._model)
        fk.qpos[:] = sink._data.qpos
        q0, q1 = ik._q.copy(), ik.home_q
        hands = [None]
        if getattr(sink, "_command_hand_guard", False):
            hands.append(sink._hand_qpos(sink._command_hand_in_force()))
    actual = fk.qpos.copy()
    for hand in hands:
        fk.qpos[:] = actual
        for adr, v in (hand or {}).items():
            fk.qpos[adr] = v
        lows = []
        for s in np.linspace(0.0, 1.0, samples):
            fk.qpos[:7] = q0 + s * (q1 - q0)
            mujoco.mj_kinematics(sink._model, fk)
            lows.append(ik._table_lows(fk))
        start_p, start_f = lows[0]
        which = "" if hand is None else " (commanded hand)"
        for low_p, low_f in lows[1:]:
            if low_p < table.z + table.clearance and low_p < start_p - 1e-6:
                return f"home path takes the arm/hand{which} to {(low_p - table.z) * 100:.1f} cm above the table"
            if low_f < table.z + table.finger_clearance and low_f < start_f - 1e-6:
                return f"home path takes the fingers{which} to {(low_f - table.z) * 100:.1f} cm above the table"
    return None


class RealFollow:
    """Control tick for hardware: glove watchdog, feedback gate, clutch open at start, fail-stop.

    ``tick`` is synchronous so tests can drive it with a scripted clock; ``run`` loops it."""

    def __init__(self, sink, actions_q: "queue.Queue[object]", glove_hold_s: float = GLOVE_HOLD_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.sink = sink
        self.actions = actions_q
        self.glove_hold_s = float(glove_hold_s)
        self.clock = clock
        self.hand = sink.home_position()
        self.hand_at: float | None = None  # last glove command arrival
        self.glove_held = False
        self.feedback_stale = False
        self.failure: BaseException | None = None
        self.counts = {"ticks": 0, "dispatch": 0, "feedback_stale": 0, "glove_hold": 0, "glove_hold_events": 0,
                       "feedback_recoveries": 0, "home_cancelled": 0, "hand_feedback_missing": 0,
                       "hand_table_hold": 0, "home_table_cancelled": 0, "hand_candidates_dropped": 0}
        # True from a tick whose feedback (arm stale / hand incomplete) was invalid until the next valid
        # tick: the glove candidate cached or queued meanwhile is dropped there, and the hand waits for a
        # glove command polled after that tick.
        self._feedback_gap = False
        self._hand_missing_logged = False
        sink.set_arm_clutch(False)  # start disengaged: the arm holds, the tracker is ignored
        sink.hand_send_enabled = False  # no Orca command before the first glove command

    @property
    def glove_state(self) -> str:
        if self.hand_at is None:
            return "none"
        return "HOLD" if self.glove_held else "live"

    def _poll_hand(self, now: float) -> bool:
        from orca_core import OrcaJointPositions
        from orca_teleop.pipeline import _SHUTDOWN

        while True:
            try:
                item = self.actions.get_nowait()
            except queue.Empty:
                break
            if item is _SHUTDOWN:
                self._stop_hand("shutdown item")
                return False
            if isinstance(item, OrcaJointPositions):
                self.hand, self.hand_at = item, now
        held = self.hand_at is not None and now - self.hand_at >= self.glove_hold_s
        if held and not self.glove_held:
            self.counts["glove_hold_events"] += 1
            logger.warning("no glove command for %.2f s: hand holds its last command", now - self.hand_at)
        elif self.glove_held and not held:
            logger.info("glove commands back: hand follows again")
        self.glove_held = held
        if held:
            self.counts["glove_hold"] += 1
        return True

    def tick(self) -> bool:
        """One control step; False = stop (shutdown item or a failure, after which nothing is sent)."""
        if self.failure is not None:
            return False
        try:
            if self._viewer_failed():
                return False
            now = self.clock()
            self.counts["ticks"] += 1
            if not self._poll_hand(now):
                return False
            nero = self.sink._nero
            if nero.hardware:
                nero.refresh()
                stale = not nero.feedback_fresh()
                if stale != self.feedback_stale:
                    (logger.warning if stale else logger.info)(
                        "Nero feedback %s", "stale: no IK step, no command" if stale else "fresh again: input re-anchors")
                if self.feedback_stale and not stale:
                    self._recover_feedback()
                self.feedback_stale = stale
                if stale:
                    self.counts["feedback_stale"] += 1
                    ik = self.sink._arm_ik
                    with self.sink._lock:
                        if ik.homing:  # a home move needs live feedback: cancel it
                            ik._homing = False
                            self.counts["home_cancelled"] += 1
                            logger.warning("home move cancelled: stale Nero feedback")
                        ik.recenter()
                    self.sink.hand_send_enabled = False
                    self._feedback_gap = True
                    self.sink.refresh()
                    return True
            if self.sink._orca.hardware and not self._hand_feedback_ok():
                # the table guard needs the real hand pose: without it no IK step and no command
                self.counts["hand_feedback_missing"] += 1
                with self.sink._lock:
                    self.sink._arm_ik.recenter()
                self.sink.hand_send_enabled = False
                self._feedback_gap = True
                return True
            if self._viewer_failed():  # the viewer thread failed during this tick
                return False
            if self._feedback_gap:
                self._drop_hand_candidate()
            self.sink.hand_send_enabled = self.glove_state == "live"
            cancels = getattr(self.sink._arm_ik, "home_table_cancels", 0)
            self.sink.dispatch_action(self.hand)
            self.counts["dispatch"] += 1
            if getattr(self.sink._arm_ik, "home_table_cancels", 0) != cancels:
                self.counts["home_table_cancelled"] += 1
                logger.warning("home move cancelled: the next step would go lower under the table clearance "
                               "(clutch stays open; h checks the path again)")
            if getattr(self.sink, "hand_table_held", False):
                self.counts["hand_table_hold"] += 1
            return True
        except Exception as exc:  # fail-stop: no further commands from this loop
            self.failure = exc
            self._stop_hand(f"control step failed: {exc!r}")
            logger.exception("real_follow control step failed: stopping, no further commands")
            return False

    def _drop_hand_candidate(self) -> None:
        """First valid tick after invalid feedback: the glove command held from before (taken while
        the hand / arm state was unknown, or queued until this tick) is never sent. The hand command
        output stays off (glove "none") until a glove command arrives on a later tick; it then passes
        the usual gates (glove watchdog, table guard, send boundary)."""
        self._feedback_gap = False
        if self.hand_at is not None:
            self.counts["hand_candidates_dropped"] += 1
            logger.info("feedback valid again: earlier glove command dropped; the hand waits for a new one")
        self.hand_at = None
        self.glove_held = False

    def _stop_hand(self, reason: str) -> None:
        """Latch the Orca output closed: from here no hand command reaches the device."""
        self.sink.hand_send_enabled = False
        stop_output = getattr(self.sink, "stop_hand_output", None)
        if stop_output is not None:
            stop_output(reason)

    def _viewer_failed(self) -> bool:
        """The viewer thread stopped on an exception (``viewer_error``, e.g. its idle hardware
        refresh): the ghost can no longer be checked, so the loop stops (fail-stop, as any loop
        exception) and main() closes the devices and saves the log."""
        err = getattr(self.sink, "viewer_error", None)
        if err is None:
            return False
        self.failure = err
        self._stop_hand(f"viewer error: {err!r}")
        logger.error("viewer stopped on an error (%r): stopping, no further commands", err)
        return True

    def _hand_feedback_ok(self) -> bool:
        """Read the Orca now; True when every joint of this reading came back finite. Validating
        drivers (REAL: strict reads; shadow: read-only driver) report a failed or invalid joint as
        NaN in the same reading, never as 0 or a held value. The mirror (and with it the IK's table
        guard) is then set to this reading and the arm feedback before the IK step."""
        sink = self.sink
        try:
            deg = sink._orca.refresh()
        except Exception:
            logger.exception("Orca feedback read failed")
            return False
        if not deg or any(deg.get(j) is None or not math.isfinite(float(deg[j])) for j in sink._orca_joint_ids):
            if not self._hand_missing_logged:
                logger.warning("Orca feedback incomplete: arm holds (no IK step, no command)")
            self._hand_missing_logged = True
            return False
        self._hand_missing_logged = False
        with sink._lock:
            sink._advance(sink._nero_cmd.copy())
        return True

    def _recover_feedback(self) -> None:
        """Feedback is fresh again: restart from where the arm really is (it may have moved); if it
        moved more than FEEDBACK_RECOVERY_TOL, open the clutch (re-engage goes through the c gate)."""
        sink = self.sink
        moved = float(np.max(np.abs(sink._nero.q - sink._nero_cmd)))
        sink._adopt_nero_feedback()
        sink._nero._last_sent = None
        self.counts["feedback_recoveries"] += 1
        if moved > FEEDBACK_RECOVERY_TOL:
            sink.set_arm_clutch(False)
            logger.warning("arm moved %.1f deg while feedback was stale: restarted from its pose, clutch OPEN",
                           math.degrees(moved))

    def run(self, stop: threading.Event, control_hz: float) -> None:
        period = 1.0 / control_hz
        while not stop.is_set():
            t0 = time.monotonic()
            if not self.tick():
                stop.set()
                break
            stop.wait(max(0.0, period - (time.monotonic() - t0)))
        self._stop_hand("stop")


class RealKeyCommands(KeyCommands):
    """c engages only from a safe pose, h checks the path and leaves the clutch open, no o."""

    HELP = ("keys (this terminal, no Enter): c = clutch on/off (starts OFF), r = recenter, "
            "h = home (slow joint move, clutch stays off)")

    def __init__(self, sink, stop: threading.Event) -> None:
        super().__init__(sink, stop)

    @property
    def clutch_engaged(self) -> bool:  # the IK's state (the loop may open the clutch itself)
        return self._sink._arm_ik.clutch_engaged

    @clutch_engaged.setter
    def clutch_engaged(self, _value) -> None:
        pass

    def handle(self, key: str) -> None:
        key = key.lower()
        sink = self._sink
        if key == "c":
            if self.clutch_engaged:
                sink.set_arm_clutch(False)
                print("[key] clutch OPEN: arm holds", flush=True)
                return
            reason = engage_refusal(sink)
            if reason is not None:
                print(f"[key] clutch NOT engaged: {reason}", flush=True)
                return
            sink.set_arm_clutch(True)
            print("[key] clutch ENGAGED: arm follows from here", flush=True)
        elif key == "r":
            sink.recenter_arm()
            print("[key] recenter: arm stays, current hand place is the new reference", flush=True)
        elif key == "h":
            reason = home_path_refusal(sink)
            if reason is not None:
                print(f"[key] home refused: {reason}", flush=True)
                return
            sink.set_arm_clutch(False)
            sink.home_arm()
            print("[key] home: arm returns slowly (0.5 rad/s); clutch stays OPEN, press c to follow", flush=True)


class HaltEvent(threading.Event):
    """The run's stop event: ``set()`` first latches the Orca output closed (no lock, no logging:
    safe from the SIGINT handler), so no hand command is sent once a stop is visible to any thread."""

    def __init__(self, sink) -> None:
        super().__init__()
        self._sink = sink

    def set(self) -> None:
        self._sink.stop_hand_output("stop signal", wait=False)
        super().set()


def guarded(target: Callable[[], None], stop: threading.Event, name: str, failures: list) -> Callable[[], None]:
    """Thread body that stops the whole run if ``target`` raises (status, keys)."""
    def body() -> None:
        try:
            target()
        except Exception as exc:
            failures.append((name, exc))
            logger.exception("%s thread failed: stopping", name)
            stop.set()
    return body


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nero-output", choices=OUTPUT_MODES, default="sim")
    p.add_argument("--orca-output", choices=OUTPUT_MODES, default="sim")
    p.add_argument("--nero-can", default="can0")
    p.add_argument("--orca-model-path", default=None,
                   help="hand config.yaml, required with --orca-output shadow (e.g. config/orcahand_right/config.yaml)")
    p.add_argument("--nero-speed", type=int, default=NERO_SPEED_DEFAULT,
                   help=f"SDK joint-move speed %% (1..{NERO_SPEED_MAX}, default {NERO_SPEED_DEFAULT})")
    p.add_argument("--table-z-cm", type=float, default=None,
                   help="REQUIRED: measured table top height in the Nero base frame, cm")
    p.add_argument("--hand-home", choices=sorted(HAND_HOMES), default="down30")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--socket", default=DEFAULT_SOCKET)
    p.add_argument("--rokoko", action="store_true", help="Orca fingers + wrist from the Rokoko glove")
    p.add_argument("--rokoko-port", type=int, default=None)
    p.add_argument("--urdf-path", default=_default_urdf())
    p.add_argument("--wrist-gain", type=float, default=None)
    p.add_argument("--wrist-deadband", type=float, default=None)
    p.add_argument("--wrist-max-flex", type=float, default=None)
    p.add_argument("--control-hz", type=float, default=15.0)
    p.add_argument("--seconds", type=float, default=0.0)
    p.add_argument("--log", type=Path, default=None, help="per-tick record (.npz); never overwrites")
    p.add_argument("--no-viewer", dest="viewer", action="store_false")
    p.add_argument("--no-keys", dest="keys", action="store_false")
    p.add_argument("--diag-accept-state18", action="store_true",
                   help="diagnostics only; refused with any shadow/real output")
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s | %(message)s", datefmt="%H:%M:%S")
    try:
        table_z = preflight(args.nero_output, args.orca_output, args.table_z_cm, args.diag_accept_state18,
                            args.nero_speed, args.control_hz, args.orca_model_path)
    except PreflightError as exc:
        parser.error(str(exc))
    if args.log is not None:
        args.log = require_new(args.log, ".npz")
    wrist_opts = wrist_options(args, "position-first")
    calib = TrackerCalibration.load(args.config)
    if args.rokoko:
        if args.urdf_path is None:
            parser.error("--urdf-path is required for --rokoko (or export ORCAHAND_DESCRIPTION_DIR)")
        if not calib.forearm:
            parser.error("the calibration has no forearm block (tracker mode Orca wrist)")
    if not confirm_real(args.nero_output, args.orca_output):
        print("not confirmed: nothing connected")
        return

    sink = make_sink(args.nero_output, args.orca_output, table_z, args.hand_home, nero_can=args.nero_can,
                     nero_speed=args.nero_speed, control_hz=args.control_hz, show_viewer=args.viewer,
                     orca_model_path=args.orca_model_path)
    stop = HaltEvent(sink)
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    actions: queue.Queue = queue.Queue(maxsize=8)
    cli = None
    wrist = None
    loop = None
    log = None
    failures: list = []
    t0 = time.monotonic()
    try:
        sink.connect()
        sink.set_robot_frame_scale(calib.translation_scale)
        loop = RealFollow(sink, actions)
        ik = sink._arm_ik
        print(f"outputs nero={args.nero_output} orca={args.orca_output}; profile: joints <= {REAL_MAX_JOINT_SPEED} rad/s,"
              f" EE <= {REAL_MAX_EE_SPEED} m/s, table z {table_z * 100:+.1f} cm (fingers +{REAL_FINGER_CLEARANCE * 100:.0f},"
              f" rest +{REAL_CLEARANCE * 100:.0f} cm), home {args.hand_home}; workspace lo"
              f" {np.round(ik._clamp_lo * 100, 1)} hi {np.round(ik._clamp_hi * 100, 1)} cm", flush=True)
        print("clutch OPEN: the arm holds. Press c to follow (h first if c is refused).", flush=True)
        cli = VutClient(args.socket, client_name="nero_orca_real_follow", accept_state18=args.diag_accept_state18)
        cli.start()
        source = TrackerArmSource(cli, calib, sink, use_orientation=True)
        threading.Thread(target=source.run, args=(stop,), name="tracker-arm", daemon=True).start()
        if args.keys and sys.stdin.isatty():
            print(RealKeyCommands.HELP, flush=True)
            threading.Thread(target=guarded(RealKeyCommands(sink, stop).run, stop, "keys", failures),
                             name="keys", daemon=True).start()
        if args.rokoko:
            from rokoko.retarget import RokokoHandRetargeter
            from rokoko.stream import DEFAULT_PORT, RokokoReceiver
            from rokoko.worker import rokoko_worker
            from tracker.wrist_flex import ORCA_WRIST_LIMITS_DEG, ForearmCalibration, WristFlexEstimator

            receiver = RokokoReceiver(args.rokoko_port or DEFAULT_PORT)
            retargeter = RokokoHandRetargeter(sink.retarget_model_path, args.urdf_path, smoothing=0.8, max_step_deg=30.0)
            estimator = WristFlexEstimator(ForearmCalibration.from_dict(calib.forearm), gain=wrist_opts["gain"],
                                           deadband_deg=wrist_opts["deadband_deg"],
                                           limits_deg=(ORCA_WRIST_LIMITS_DEG[0], wrist_opts["max_flex_deg"]))
            wrist = OrcaWristFromGlove(cli, calib.serial or None, estimator, sink)
            threading.Thread(target=rokoko_worker, args=(receiver, retargeter, actions, stop),
                             kwargs={"positions_hook": wrist}, name="rokoko", daemon=True).start()
        log = TickLog(CommandPose(sink)) if args.log is not None else None

        def status() -> None:
            t_end = None if args.seconds <= 0 else time.monotonic() + args.seconds
            next_print = time.monotonic()
            while not stop.wait(1.0 / args.control_hz):
                now = time.monotonic()
                if log is not None:
                    log.sample(sink, source, wrist, t0)
                if t_end is not None and now > t_end:
                    stop.set()
                    break
                if now < next_print:
                    continue
                next_print = now + 1.0
                pose = cli.latest(serial=calib.serial or None)
                st = f"{state_label(cli.state(pose.device_id))}/{cli.tracking(pose.device_id).name}" if pose else "no tracker"
                ik_s = sink._arm_ik
                arm = ("FEEDBACK-STALE" if loop.feedback_stale else "HOME" if ik_s.homing
                       else "CLUTCH" if not ik_s.clutch_engaged else "HOLD" if sink.arm_holding else "FOLLOW")
                w = walls(ik_s)
                edge = (("  WALL" if w.any() else "") + ("  REACH" if ik_s.reach_limited else "")
                        + ("  HAND-TABLE" if sink.hand_table_held else ""))
                glove = f"  glove {loop.glove_state}{'' if sink.hand_send_enabled else ' (hand not sent)'}" if args.rokoko else ""
                print(f"[{st}] arm {arm}{edge}{glove}  orca wrist {sink._wrist_deg():+5.1f} deg"
                      f"  ticks {loop.counts['dispatch']}/{loop.counts['ticks']}", flush=True)

        threading.Thread(target=guarded(status, stop, "status", failures), name="status", daemon=True).start()
        loop.run(stop, args.control_hz)
    finally:
        stop.set()
        if cli is not None:
            try:
                cli.stop()
            except Exception:  # must not skip releasing the devices
                logger.exception("tracker client stop failed")
        sink.close()
        if sink.hand_close_incomplete:
            print(f"ORCA hand NOT released: {sink.hand_close_incomplete}", flush=True)
        if loop is not None:
            print(f"real_follow: {loop.counts}" + (f", stopped by {loop.failure!r}" if loop.failure else "")
                  + (f", thread failures {failures}" if failures else ""))
        print(f"orca sends: {sink.hand_send_counts}")
        if log is not None and log.rows["t"]:
            ik = sink._arm_ik
            meta = {"argv": sys.argv, "entry": "real_follow", "ik_target": IK_TARGET, "mode": "position-first",
                    "outputs": {"nero": args.nero_output, "orca": args.orca_output},
                    "profile": {"max_joint_speed": REAL_MAX_JOINT_SPEED, "max_ee_speed": REAL_MAX_EE_SPEED,
                                "table_z": table_z, "clearance": REAL_CLEARANCE,
                                "finger_clearance": REAL_FINGER_CLEARANCE, "glove_hold_s": GLOVE_HOLD_S},
                    "hand_home": args.hand_home, "rokoko": args.rokoko, "wrist": wrist_opts,
                    "control_hz": args.control_hz, "calibration": calib.to_dict()}
            if ik is not None:
                meta["rotation"] = dataclasses.asdict(ik._rotation)
            print(f"log -> {log.save(args.log, meta)}")


if __name__ == "__main__":
    main()
