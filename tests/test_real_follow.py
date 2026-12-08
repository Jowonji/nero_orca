"""tracker.real_follow (H0): preflight refusals, the hardware profile, start without a home move or
following, input loss / recovery, stale feedback, fail-stop, against FakeNero / FakeOrca on a scripted
clock. No hardware, no network, no sockets."""

from __future__ import annotations

import io
import itertools
import math
import queue
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

import arm_ik
import combined_sink
import hardware
from arm_ik import POSITION_FIRST_MAX_EE_SPEED, POSITION_FIRST_MAX_JOINT_SPEED, TableGuard, position_first_options
from hardware import NERO_MAX_JOINT_SPEED, FakeNero, FakeOrca
from limits import REST_QPOS
from tracker import real_follow as rf
from tracker.arm_source import TrackerArmSource
from tracker.calibration import TrackerCalibration
from tracker.vut_client import TrackerPose, TrackingStatus
from tests.h0_fakes import hand_config_path

DT = 1 / 15
SETTLE_TOL = 1e-3  # rad (0.06 deg)
FAKE_TABLE_Z = 0.02  # injected test height (m); never the simulation's z = 0
P0 = np.array([0.1, 1.0, 0.2])  # tracker position (OpenVR, m)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class TimedNero(FakeNero):
    """FakeNero that timestamps commands and can stall its feedback (stamp frozen, like PyAgxNero)."""

    def __init__(self, q0, clock: Clock, feedback: bool = True) -> None:
        super().__init__(q0)
        self.clock = clock
        self.times: list[float] = []
        self.stall = False
        self.follow = True  # False: the joints stay put (no motion toward the last command)
        self.feedback = feedback
        self._stamp = None

    def read_q(self):
        if not self.feedback:
            return None
        if self.stall and self._stamp is not None:
            return self.q.copy(), self._stamp
        if not self.follow:
            self._stamp = hardware.time.monotonic()
            return self.q.copy(), self._stamp
        q, self._stamp = super().read_q()
        return q, self._stamp

    def send_q(self, q) -> None:
        super().send_q(q)
        self.times.append(self.clock())


class ScriptedClient:
    def __init__(self) -> None:
        self.next: TrackerPose | None = None

    def latest_valid(self, **kw):
        if isinstance(self.next, Exception):
            raise self.next
        return self.next


def tracker_pose(position, epoch=1) -> TrackerPose:
    return TrackerPose(device_id=3, serial="TRK1", timestamp_ns=0, recv_ns=0, position=np.asarray(position, float),
                       orientation=np.array([0.0, 0.0, 0.0, 1.0]), velocity=np.zeros(3), angular_velocity=np.zeros(3),
                       flags=0, state=2, tracking=TrackingStatus.POSE, valid_epoch=epoch)


def orca_config():
    from orca_core import OrcaHandConfig

    return OrcaHandConfig.from_config_path(config_path=str(combined_sink._orca_core_config_path("right")))


def quiet(fn, *a, **kw):
    with redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


# --------------------------------------------------------------------------- preflight


class PreflightTest(unittest.TestCase):
    def test_missing_table_height_is_refused(self) -> None:
        with self.assertRaisesRegex(rf.PreflightError, "table-z-cm is required"):
            rf.preflight("real", "shadow", None, False, 10)
        with self.assertRaisesRegex(rf.PreflightError, "table-z-cm is required"):
            rf.preflight("sim", "sim", None, False, 10)

    def test_implausible_table_height_is_refused(self) -> None:
        for bad in (float("nan"), float("inf"), 45.0, -31.0):
            with self.assertRaises(rf.PreflightError, msg=bad):
                rf.preflight("shadow", "shadow", bad, False, 10)
        self.assertAlmostEqual(rf.preflight("real", "shadow", 2.0, False, 10, orca_model_path=hand_config_path()), 0.02)

    def test_state18_with_hardware_is_refused(self) -> None:
        for nero, orca in (("shadow", "shadow"), ("sim", "shadow"), ("real", "shadow")):
            with self.assertRaisesRegex(rf.PreflightError, "state18", msg=(nero, orca)):
                rf.preflight(nero, orca, 2.0, True, 10)
        rf.preflight("sim", "sim", 2.0, True, 10)  # diagnostics in sim stay allowed

    def test_output_combinations(self) -> None:
        for nero, orca in (("sim", "real"), ("shadow", "real"), ("real", "real"), ("real", "sim"), ("shadow", "sim")):
            with self.assertRaises(rf.PreflightError, msg=(nero, orca)):
                rf.preflight(nero, orca, 2.0, False, 10)
            with self.assertRaises(rf.PreflightError, msg=(nero, orca)):
                rf.make_sink(nero, orca, FAKE_TABLE_Z)  # the sink builder enforces it too
        for nero, orca in (("sim", "sim"), ("sim", "shadow"), ("shadow", "shadow"), ("real", "shadow")):
            rf.preflight(nero, orca, 2.0, False, 10, orca_model_path=hand_config_path())
        for hz in (4.9, 30.1, float("nan"), float("inf")):
            with self.assertRaises(rf.PreflightError, msg=hz):
                rf.preflight("sim", "sim", 2.0, False, 10, hz)

    def test_guarded_thread_failure_stops_run(self) -> None:
        import threading

        stop, failures = threading.Event(), []
        with self.assertLogs(rf.logger, "ERROR"):
            rf.guarded(lambda: 1 / 0, stop, "status", failures)()
        self.assertTrue(stop.is_set())
        self.assertEqual(failures[0][0], "status")

    def test_speed_percent_and_modes(self) -> None:
        for bad in (0, 21, 100):
            with self.assertRaises(rf.PreflightError):
                rf.preflight("real", "shadow", 2.0, False, bad)
        with self.assertRaises(rf.PreflightError):
            rf.preflight("fast", "sim", 2.0, False, 10)

    def test_real_needs_typed_confirmation(self) -> None:
        asked = []
        self.assertTrue(rf.confirm_real("shadow", "sim", lambda p: asked.append(p) or ""))
        self.assertEqual(asked, [])  # nothing real: no prompt
        for answer, ok in (("REAL", True), (" REAL\n", True), ("real", False), ("", False), ("yes", False)):
            self.assertEqual(quiet(rf.confirm_real, "real", "sim", lambda p, a=answer: a), ok, answer)

        def eof(_):
            raise EOFError

        self.assertFalse(quiet(rf.confirm_real, "sim", "real", eof))

    def test_main_refuses_before_anything_connects(self) -> None:
        """No sink, no tracker client, no confirmation prompt: refused at argument time."""
        cases = (
            ["--nero-output", "real", "--orca-output", "real"],  # no table height
            ["--nero-output", "shadow", "--table-z-cm", "2", "--diag-accept-state18"],
            ["--orca-output", "real", "--table-z-cm", "2", "--diag-accept-state18"],
            ["--nero-output", "real", "--orca-output", "shadow", "--table-z-cm", "2", "--nero-speed", "50"],
            ["--nero-output", "shadow", "--orca-output", "real", "--table-z-cm", "2"],  # Orca real blocked
            ["--nero-output", "real", "--table-z-cm", "2"],  # hardware arm with a simulated hand
            ["--table-z-cm", "2", "--control-hz", "2"],
            ["--table-z-cm", "2", "--control-hz", "100"],
            ["--table-z-cm", "2", "--control-hz", "nan"],
        )
        for argv in cases:
            with mock.patch.object(rf, "make_sink", side_effect=AssertionError("connected")) as ms, \
                    mock.patch.object(rf, "VutClient", side_effect=AssertionError("tracker")), \
                    mock.patch.object(rf, "confirm_real", side_effect=AssertionError("prompted")), \
                    mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit, msg=argv) as cm:
                    rf.main(argv)
                self.assertEqual(cm.exception.code, 2)
                ms.assert_not_called()

    def test_main_unconfirmed_real_connects_nothing(self) -> None:
        with mock.patch.object(rf, "make_sink", side_effect=AssertionError("connected")) as ms, \
                mock.patch.object(rf, "VutClient", side_effect=AssertionError("tracker")), \
                mock.patch.object(rf.TrackerCalibration, "load", return_value=TrackerCalibration()), \
                mock.patch("builtins.input", return_value="no"):
            quiet(rf.main, ["--nero-output", "real", "--orca-output", "shadow", "--table-z-cm", "2",
                            "--orca-model-path", hand_config_path()])
        ms.assert_not_called()


class ProfileTest(unittest.TestCase):
    def test_real_profile_values(self) -> None:
        opts = rf.real_profile_options(FAKE_TABLE_Z, "down30")
        self.assertEqual(opts["max_joint_speed"], 0.6)
        self.assertLessEqual(opts["max_joint_speed"], NERO_MAX_JOINT_SPEED)
        self.assertEqual(opts["max_ee_speed"], 0.2)
        self.assertEqual(opts["table"], TableGuard(z=FAKE_TABLE_Z, clearance=0.03, finger_clearance=0.01))
        self.assertEqual(opts["rotation"].gain, 0.0)
        self.assertTrue(opts["reach_guard"])

    def test_sim_position_first_defaults_unchanged(self) -> None:
        """sim_follow / Baseline 1 keep their values (real profile is separate)."""
        opts = position_first_options("down30")
        self.assertEqual(opts["table"], TableGuard())
        self.assertEqual((TableGuard().z, TableGuard().clearance, TableGuard().finger_clearance), (0.0, 0.01, -0.005))
        self.assertEqual((opts["max_ee_speed"], opts["max_joint_speed"]), (POSITION_FIRST_MAX_EE_SPEED, POSITION_FIRST_MAX_JOINT_SPEED))
        self.assertEqual((POSITION_FIRST_MAX_EE_SPEED, POSITION_FIRST_MAX_JOINT_SPEED), (0.5, 1.5))
        from tracker import sim_follow

        self.assertEqual((sim_follow.NERO_OUTPUT, sim_follow.ORCA_OUTPUT), ("sim", "sim"))


# --------------------------------------------------------------------------- control loop


class Rig(unittest.TestCase):
    """Sink with FakeNero / FakeOrca, scripted tracker and clock; ticks run synchronously."""

    def setUp(self) -> None:
        self.clock = Clock()
        fake_time = types.SimpleNamespace(monotonic=self.clock, perf_counter=self.clock, sleep=lambda s: None)
        for mod in (hardware, arm_ik, combined_sink):
            p = mock.patch.object(mod, "time", fake_time)
            p.start()
            self.addCleanup(p.stop)
        self.cfg = orca_config()

    def build(self, nero_mode="real", orca_mode="shadow", q0=None, table_z=FAKE_TABLE_Z, feedback=True):
        if q0 is None:
            q0 = arm_ik.NeroArmIK(probe_model(), ik_target="wrist_axis",
                                  **rf.real_profile_options(table_z)).home_q
        self.nero = TimedNero(q0, self.clock, feedback=feedback)
        self.orca = FakeOrca(self.cfg, {j: float(v) for j, v in self.cfg.neutral_position.items()})
        self.sink = rf.make_sink(nero_mode, orca_mode, table_z, nero_device=self.nero, orca_device=self.orca)
        self.sink.connect()
        self.addCleanup(self.sink.close)
        self.sink.set_robot_frame_scale(1.0)
        self.ik = self.sink._arm_ik
        self.actions: queue.Queue = queue.Queue(maxsize=8)
        self.loop = rf.RealFollow(self.sink, self.actions, clock=self.clock)
        self.client = ScriptedClient()
        self.calib = TrackerCalibration(serial="TRK1", yaw_rad=0.0)
        self.source = TrackerArmSource(self.client, self.calib, self.sink, use_orientation=True)
        self.keys = rf.RealKeyCommands(self.sink, stop=None)
        self.r_bw = self.calib.r_bw
        self.cmds: list[np.ndarray] = []
        self.targets: list[np.ndarray] = []
        self.lows: list[tuple[float, float]] | None = None
        self.sent_lows: list = []
        return self.sink

    def cmd_lows(self, q, qpos) -> tuple[float, float]:
        import mujoco

        fk = mujoco.MjData(self.sink._model)
        fk.qpos[:] = qpos
        fk.qpos[:7] = q
        mujoco.mj_kinematics(self.sink._model, fk)
        return self.ik._table_lows(fk)

    def key(self, k: str) -> str:
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.keys.handle(k)
        return buf.getvalue()

    def run_ticks(self, seconds, d_base=(0, 0, 0), valid=True, epoch=1, hand=None):
        """Tracker at P0 moved by d_base (base frame, m); ``hand``: glove command fed every tick."""
        ok = True
        for _ in range(int(round(seconds / DT))):
            self.clock.t += DT
            self.client.next = (tracker_pose(P0 + self.r_bw.T @ np.asarray(d_base, float), epoch)
                                if valid else None)
            self.source.step()
            if hand is not None:
                self.actions.put(hand)
            if self.lows is not None:  # hand state and command the IK sees this tick
                qpos_t, q_t = np.array(self.sink._data.qpos), self.sink._nero_cmd.copy()
                n_sent = len(self.nero.sent)
            ok = self.loop.tick()
            if self.lows is not None:
                # what the device received (after NeroOutput's limits), with the hand feedback of this
                # tick (the mirror is pinned to it): (previous delivered, delivered)
                for i in range(n_sent, len(self.nero.sent)):
                    prev = self.nero.sent[i - 1] if i else self.nero.q
                    self.sent_lows.append((self.cmd_lows(prev, self.sink._data.qpos),
                                           self.cmd_lows(self.nero.sent[i], self.sink._data.qpos)))
            if self.lows is not None:
                # (before, after) of the arm step with this tick's hand, and after with the next hand
                self.lows.append((self.cmd_lows(q_t, qpos_t), self.cmd_lows(self.sink._nero_cmd, qpos_t),
                                  self.cmd_lows(self.sink._nero_cmd, self.sink._data.qpos)))
            self.cmds.append(self.sink._nero_cmd.copy())
            self.targets.append(self.ik._target.copy())
            if not ok:
                break
        return ok

    def engage(self) -> None:
        self.assertIn("ENGAGED", self.key("c"))
        self.run_ticks(1.2)  # 1 s settle hold after anchoring

    def step_ratios(self) -> list[float]:
        sent, times = self.nero.sent, self.nero.times
        return [float(np.max(np.abs(sent[i] - sent[i - 1]))) / (NERO_MAX_JOINT_SPEED * (times[i] - times[i - 1]))
                for i in range(1, len(sent))]


_MODEL = None


def probe_model():
    global _MODEL
    if _MODEL is None:
        import mujoco

        _MODEL = mujoco.MjModel.from_xml_path(str(combined_sink.SCENE_XML))
    return _MODEL


def hand_with(cfg, **deg):
    from orca_core import OrcaJointPositions

    pos = {j: float(v) for j, v in cfg.neutral_position.items()}
    pos.update(deg)
    return OrcaJointPositions(pos)


class StartTest(Rig):
    def test_partial_init_failure_sends_nothing(self) -> None:
        """Nero (real) connects, then the Orca (shadow) connect fails: no arm or hand command, no Orca
        enable, and the close that main()'s finally runs stays silent too."""
        nero = TimedNero(np.array(REST_QPOS, dtype=np.float64), self.clock)
        orca = FakeOrca(self.cfg, {j: float(v) for j, v in self.cfg.neutral_position.items()})
        orca.connect = mock.Mock(side_effect=OSError("orca port"))
        sink = rf.make_sink("real", "shadow", FAKE_TABLE_Z, nero_device=nero, orca_device=orca)
        with self.assertRaises(OSError):
            sink.connect()
        sink.close()
        self.assertEqual((nero.sent, orca.sent, orca.enabled), ([], [], False))

    def test_normal_run_and_close_never_touch_the_hand(self) -> None:
        self.build()
        self.run_ticks(0.5, hand=hand_with(self.cfg, index_mcp=20.0))
        self.engage()
        self.run_ticks(1.0, d_base=(0, 0.05, 0), hand=hand_with(self.cfg, index_mcp=30.0))
        n = len(self.nero.sent)
        self.sink.close()
        self.assertEqual((self.orca.sent, self.orca.enabled), ([], False))
        self.assertEqual(len(self.nero.sent), n)  # close sends nothing to the arm

    def test_real_start_no_home_move_clutch_open_no_motion(self) -> None:
        q0 = np.array(REST_QPOS, dtype=np.float64)  # not the down30 home
        self.build(q0=q0)
        self.assertTrue(self.nero.enabled)
        self.assertEqual(self.nero.sent, [])  # connect sent nothing (no move_home)
        np.testing.assert_allclose(self.sink._nero_cmd, q0)
        self.assertFalse(self.ik.clutch_engaged)
        self.run_ticks(2.0, d_base=(0.0, 0.10, -0.10))  # operator moves 14 cm
        self.assertGreater(len(self.nero.sent), 20)
        self.assertEqual(max(float(np.max(np.abs(s - q0))) for s in self.nero.sent), 0.0)
        np.testing.assert_allclose(self.nero.q, q0)
        out = self.key("c")  # far from the workspace: engage refused
        self.assertIn("NOT engaged", out)
        self.assertFalse(self.ik.clutch_engaged)

    def test_shadow_start_never_enables_or_sends(self) -> None:
        q0 = np.array(REST_QPOS, dtype=np.float64)
        self.build("shadow", "shadow", q0=q0)
        self.run_ticks(1.0)
        self.key("h")
        self.run_ticks(4.0, d_base=(0, 0.05, 0))
        self.assertFalse(self.nero.enabled or self.orca.enabled)
        self.assertEqual((self.nero.sent, self.orca.sent), ([], []))

    def test_no_feedback_at_connect_refuses(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "no fresh Nero joint feedback"):
            self.build(feedback=False)
        self.assertEqual(self.nero.sent, [])

    def test_home_key_then_engage(self) -> None:
        q0 = np.array(REST_QPOS, dtype=np.float64)
        self.build(q0=q0)
        self.assertIn("home:", self.key("h"))
        self.run_ticks(6.0)
        self.assertFalse(self.ik.homing)
        np.testing.assert_allclose(self.sink._nero_cmd, self.ik.home_q, atol=1e-9)
        self.assertFalse(self.ik.clutch_engaged)  # h leaves the clutch open
        self.assertLessEqual(max(self.step_ratios()), 1.0 + 1e-9)
        self.engage()
        self.assertTrue(self.ik.clutch_engaged)

    def test_home_refused_when_path_dips_below_table(self) -> None:
        self.build(q0=np.array(REST_QPOS, dtype=np.float64))
        q0, q1 = self.ik._q.copy(), self.ik.home_q
        j = int(np.argmax(np.abs(q1 - q0)))

        def lows(fk):  # scripted: the path midpoint dips below the clearance
            s = (fk.qpos[j] - q0[j]) / (q1[j] - q0[j])
            return (FAKE_TABLE_Z + 0.05 - 0.08 * math.sin(math.pi * s), 1.0)

        with mock.patch.object(self.ik, "_table_lows", side_effect=lows):
            self.assertIn("home refused", self.key("h"))
        self.assertFalse(self.ik.homing)
        self.assertIsNone(rf.home_path_refusal(self.sink))  # the real path from REST is clear


class LimitsTest(Rig):
    def test_speed_caps_and_step_ratio(self) -> None:
        self.build()
        self.engage()
        n0 = len(self.nero.sent)
        # fast, large operator motion: 25 cm sideways jumps back and forth, then up / down
        for d in ((0, 0.25, 0), (0, -0.25, 0), (0.10, 0.0, 0.08), (-0.10, 0.20, -0.05), (0, 0, 0)):
            self.run_ticks(1.5, d_base=d)
        ratios = self.step_ratios()[n0:]
        self.assertLessEqual(max(ratios), 1.0 + 1e-9)
        self.assertGreater(max(ratios), 0.9)  # the cap was actually reached
        cmd_steps = [float(np.max(np.abs(b - a))) for a, b in zip(self.cmds, self.cmds[1:])]
        self.assertLessEqual(max(cmd_steps), rf.REAL_MAX_JOINT_SPEED * DT + 1e-9)
        ee_steps = [float(np.linalg.norm(b - a)) for a, b in zip(self.targets, self.targets[1:])]
        self.assertLessEqual(max(ee_steps), rf.REAL_MAX_EE_SPEED * DT + 1e-9)
        self.assertGreater(max(ee_steps), 0.9 * rf.REAL_MAX_EE_SPEED * DT)
        self.__class__.report = {**getattr(self.__class__, "report", {}), "step_ratio_max": max(ratios), "ee_speed_max": max(ee_steps) / DT,
                                 "joint_speed_max": max(cmd_steps) / DT, "sends": len(ratios) + 1}

    def test_table_clearance_holds(self) -> None:
        """Fingers +1 cm, the rest +3 cm over the injected table height, with the hand mirrored from
        its (fake) feedback: no arm step goes under a line (or lower, once there), and with a still
        hand the finger low never goes under its line at all."""
        self.build()
        self.engage()
        self.lows = []
        for d in ((0, 0, -0.30), (-0.12, 0.10, -0.30), (0.15, -0.20, -0.30)):
            self.run_ticks(3.0, d_base=d)
        rows = np.array(self.lows) - FAKE_TABLE_Z  # (tick, before/after/after+hand, protected/finger)
        before, after, settled = rows[:, 0], rows[:, 1], rows[:, 2]
        for k, line in ((0, rf.REAL_CLEARANCE), (1, rf.REAL_FINGER_CLEARANCE)):
            below = after[:, k] < line - 1e-9
            self.assertTrue(np.all(after[below, k] >= before[below, k] - 1e-9),
                            f"an arm step lowered part {k} under its line")
            self.assertGreaterEqual(settled[:, k].min(), line - 1e-6)
        self.assertLess(after[:, 1].min(), rf.REAL_FINGER_CLEARANCE + 0.002)  # the guard stopped the fingers
        sent = np.array(self.sent_lows)[:, 1] - FAKE_TABLE_Z  # delivered joint values, real hand pose
        self.assertGreater(len(sent), 100)
        self.assertGreaterEqual(sent[:, 0].min(), rf.REAL_CLEARANCE - 1e-6)
        self.assertGreaterEqual(sent[:, 1].min(), rf.REAL_FINGER_CLEARANCE - 1e-6)
        self.assertLessEqual(max(self.step_ratios()), 1.0 + 1e-9)
        self.__class__.report = {**getattr(self.__class__, "report", {}),
                                 "protected_low_cm": settled[:, 0].min() * 100,
                                 "finger_low_cm": settled[:, 1].min() * 100,
                                 "sent_protected_low_cm": sent[:, 0].min() * 100,
                                 "sent_finger_low_cm": sent[:, 1].min() * 100,
                                 "sent_step_ratio_max": max(self.step_ratios())}

    def test_hand_moves_at_the_table_arm_never_goes_lower(self) -> None:
        """Arm and hand change together at the finger line: the (externally moved) hand is seen from its
        feedback, and arm steps that would lower any part under its line are refused."""
        adr = None
        self.build()
        adr = self.sink._orca_qpos_adr["wrist"]
        self.engage()
        self.lows = []
        self.run_ticks(3.0, d_base=(0, 0, -0.30))  # down to the finger line
        for deg in (10.0, 20.0, 30.0, 15.0, 0.0):
            self.orca.deg["wrist"] = deg  # the hand flexes on its own (fake feedback)
            self.run_ticks(0.6, d_base=(0, 0.05, -0.30))
            self.assertAlmostEqual(float(self.sink._data.qpos[adr]), math.radians(deg), places=9)
        rows = np.array(self.lows) - FAKE_TABLE_Z
        before, after = rows[:, 0], rows[:, 1]
        for k, line in ((0, rf.REAL_CLEARANCE), (1, rf.REAL_FINGER_CLEARANCE)):
            below = after[:, k] < line - 1e-9
            self.assertTrue(np.all(after[below, k] >= before[below, k] - 1e-9), f"arm lowered part {k}")
        sent = np.array(self.sent_lows) - FAKE_TABLE_Z  # (send, prev/delivered, part)
        for k, line in ((0, rf.REAL_CLEARANCE), (1, rf.REAL_FINGER_CLEARANCE)):
            below = sent[:, 1, k] < line - 1e-9
            self.assertTrue(np.all(sent[below, 1, k] >= sent[below, 0, k] - 1e-9), f"a delivered step lowered part {k}")
        self.assertLessEqual(max(self.step_ratios()), 1.0 + 1e-9)
        # the hand's own flex put the fingers under their line: a violation the arm cannot undo, not clearance
        self.assertLess(sent[:, 1, 1].min(), rf.REAL_FINGER_CLEARANCE)
        self.__class__.report = {**getattr(self.__class__, "report", {}),
                                 "hand_flex_finger_low_cm": rows[:, 2, 1].min() * 100,
                                 "hand_flex_sends_under_finger_line": int(np.sum(sent[:, 1, 1] < rf.REAL_FINGER_CLEARANCE)),
                                 "hand_flex_arm_lowering_mm": float(np.max(np.where(after < np.array(
                                     [rf.REAL_CLEARANCE, rf.REAL_FINGER_CLEARANCE]), before - after, 0.0))) * 1000}

    def test_nan_on_reread_after_dispatch_does_not_reach_the_mirror(self) -> None:
        """dispatch_action re-reads the hand after sending; a NaN / missing joint there must not enter
        the model (it would corrupt the pose the next guard check uses)."""
        self.build()
        self.engage()
        adr = self.sink._orca_qpos_adr
        good = self.orca.read_deg
        calls = itertools.count()

        def flaky():  # tick order: guard read (good), then the post-send re-read (NaN / missing)
            deg = good()
            if next(calls) % 2:
                deg = {**deg, "index_mcp": float("nan")}
                deg.pop("wrist")
            return deg

        before = {j: float(self.sink._data.qpos[a]) for j, a in adr.items()}
        s0 = len(self.nero.sent)
        self.lows = []
        with mock.patch.object(self.orca, "read_deg", flaky):
            for _ in range(20):
                self.run_ticks(DT, d_base=(0, 0.06, -0.1))
                self.assertTrue(np.all(np.isfinite(self.sink._data.qpos)))
                self.assertTrue(np.all(np.isfinite(self.sink._data.ctrl)))
        for j, a in adr.items():
            self.assertAlmostEqual(float(self.sink._data.qpos[a]), before[j], places=9)
        self.assertGreater(len(self.nero.sent), s0)  # each tick's own guard read was complete
        self.assertTrue(all(np.all(np.isfinite(q)) for q in self.nero.sent))
        sent = np.array(self.sent_lows)[:, 1] - FAKE_TABLE_Z
        self.assertGreaterEqual(sent[:, 0].min(), rf.REAL_CLEARANCE - 1e-6)
        self.assertGreaterEqual(sent[:, 1].min(), rf.REAL_FINGER_CLEARANCE - 1e-6)

    def test_missing_hand_feedback_holds_the_arm(self) -> None:
        self.build()
        self.engage()
        self.run_ticks(1.0, d_base=(0, 0.05, 0))
        s0, q_held = len(self.nero.sent), self.sink._nero_cmd.copy()
        good = self.orca.read_deg
        for broken in (lambda: {**good(), "index_mcp": float("nan")}, lambda: {k: v for k, v in good().items() if k != "wrist"},
                       mock.Mock(side_effect=OSError("serial"))):
            with mock.patch.object(self.orca, "read_deg", broken):
                self.run_ticks(0.5, d_base=(0, 0.12, -0.2))
            self.assertEqual(len(self.nero.sent), s0)  # no arm command without the hand's pose
            np.testing.assert_allclose(self.sink._nero_cmd, q_held)
        self.assertGreater(self.loop.counts["hand_feedback_missing"], 20)
        i0 = len(self.cmds)
        self.run_ticks(1.5, d_base=(0, 0.12, -0.2))  # back: re-anchors, no catch-up
        self.assertLess(max(float(np.linalg.norm(t - self.targets[i0 - 1])) for t in self.targets[i0:]), 1e-4)


class InputLossTest(Rig):
    def assert_still(self, cmds, tol=1e-9) -> None:
        """Joint commands stay put (tol in rad; re-anchoring leaves only the redundant DoF's slow
        settle toward home, well under 1e-3 rad) and so does the IK target point."""
        ref = cmds[0]
        self.assertLessEqual(max(float(np.max(np.abs(c - ref))) for c in cmds), tol)

    def test_tracker_loss_holds_and_recovery_reanchors(self) -> None:
        self.build()
        self.engage()
        self.run_ticks(1.0, d_base=(0, 0.05, 0))
        i0, s0 = len(self.cmds), len(self.nero.sent)
        self.run_ticks(1.0, valid=False)  # lost
        self.assert_still(self.cmds[i0 - 1:])
        self.assertTrue(self.sink.arm_holding)
        self.assertEqual(len(self.nero.sent) - s0, 15)  # holding commands only, equal to the held pose
        self.assert_still([self.cmds[i0 - 1], *self.nero.sent[s0:]])
        # recovers 12 cm away on a new epoch: re-anchor, no jump
        i1 = len(self.cmds)
        self.run_ticks(2.0, d_base=(0, 0.17, -0.05), epoch=2)
        self.assert_still(self.cmds[i1 - 1:], tol=SETTLE_TOL)
        self.assertLess(max(float(np.linalg.norm(t - self.targets[i1 - 1])) for t in self.targets[i1:]), 1e-4)
        t1 = self.ik._target.copy()
        self.run_ticks(1.5, d_base=(0, 0.20, -0.05), epoch=2)  # +3 cm after recovery
        moved = self.ik._target - t1
        np.testing.assert_allclose(moved, [0, 0.03, 0], atol=2e-3)

    def test_epoch_change_without_gap_reanchors(self) -> None:
        self.build()
        self.engage()
        self.run_ticks(1.0, d_base=(0, 0.05, 0))
        i0 = len(self.cmds)
        self.run_ticks(1.5, d_base=(0, -0.10, 0), epoch=7)  # reconnect: new epoch, 15 cm jump
        self.assert_still(self.cmds[i0 - 1:], tol=SETTLE_TOL)
        self.assertLess(max(float(np.linalg.norm(t - self.targets[i0 - 1])) for t in self.targets[i0:]), 1e-4)

    def test_glove_gate_no_hand_command_before_first_glove(self) -> None:
        """Hand-command logic with a FakeOrca in real mode (the CLI refuses Orca real; unblocked here
        only to observe what the loop would send): nothing before the first glove command, nothing
        while the glove is held, the newest command once it is back."""
        with mock.patch.object(rf, "ORCA_REAL_BLOCKED", False):
            self.build(orca_mode="real")
        self.assertEqual(self.orca.sent, [])  # connect sent nothing
        self.run_ticks(1.0)  # no glove yet
        self.assertEqual((self.loop.glove_state, self.orca.sent), ("none", []))
        self.run_ticks(0.5, hand=hand_with(self.cfg, index_mcp=20.0))
        self.assertEqual(self.loop.glove_state, "live")
        self.assertEqual(self.orca.sent[-1]["index_mcp"], 20.0)
        self.run_ticks(0.4)  # 0.4 s without glove: still live
        self.assertEqual(self.loop.glove_state, "live")
        n0 = len(self.orca.sent)
        self.run_ticks(0.6)  # past 0.5 s: hold, nothing sent
        self.assertEqual(self.loop.glove_state, "HOLD")
        self.assertEqual(self.loop.counts["glove_hold_events"], 1)
        self.assertLessEqual(len(self.orca.sent) - n0, 2)  # only the ticks before 0.5 s
        n1 = len(self.orca.sent)
        self.run_ticks(0.5)
        self.assertEqual(len(self.orca.sent), n1)
        self.run_ticks(0.2, hand=hand_with(self.cfg, index_mcp=35.0))
        self.assertEqual(self.loop.glove_state, "live")
        self.assertEqual(self.orca.sent[-1]["index_mcp"], 35.0)

    def test_shadow_hand_never_written(self) -> None:
        self.build()
        self.run_ticks(0.5, hand=hand_with(self.cfg, index_mcp=20.0))
        self.engage()
        self.run_ticks(1.0, d_base=(0, 0.05, 0), hand=hand_with(self.cfg, index_mcp=30.0))
        self.assertEqual((self.orca.sent, self.orca.enabled), ([], False))

    def test_stale_feedback_sends_nothing_and_reanchors(self) -> None:
        self.build()
        self.engage()
        self.run_ticks(1.0, d_base=(0, 0.05, 0))
        s0, q_held = len(self.nero.sent), self.sink._nero_cmd.copy()
        self.nero.stall = True
        self.clock.t += 0.3  # feedback older than NERO_FEEDBACK_TIMEOUT from here on
        self.run_ticks(1.0, d_base=(0, 0.15, 0))  # operator keeps moving 10 cm
        self.assertTrue(self.loop.feedback_stale)
        self.assertEqual(len(self.nero.sent), s0)  # nothing sent
        np.testing.assert_allclose(self.sink._nero_cmd, q_held)
        self.assertGreater(self.loop.counts["feedback_stale"], 10)
        self.nero.stall = False
        i0 = len(self.cmds)
        self.run_ticks(1.5, d_base=(0, 0.15, 0))  # back: no catch-up to where the hand went
        self.assertFalse(self.loop.feedback_stale)
        self.assert_still([q_held, *self.cmds[i0:]], tol=SETTLE_TOL)
        self.assertLess(max(float(np.linalg.norm(t - self.targets[i0 - 1])) for t in self.targets[i0:]), 1e-4)
        self.assertLessEqual(max(self.step_ratios()), 1.0 + 1e-9)


class RecoveryTest(Rig):
    def stall(self, seconds, **kw) -> None:
        self.nero.stall = True
        self.clock.t += 0.3
        self.run_ticks(seconds, **kw)

    def test_feedback_recovery_with_displacement_opens_clutch_no_catch_up(self) -> None:
        self.build()
        self.engage()
        self.run_ticks(1.0, d_base=(0, 0.05, 0))
        self.nero.follow = False
        q_old = self.sink._nero_cmd.copy()
        self.stall(0.5, d_base=(0, 0.05, 0))
        s0 = len(self.nero.sent)
        self.nero.q = self.nero.q + np.radians([3.0, -2.0, 0, 1.5, 0, 0, 0])  # pushed while feedback was out
        self.nero.stall = False
        with self.assertLogs(rf.logger, "WARNING"):
            self.run_ticks(1.5, d_base=(0, 0.08, 0))
        self.assertFalse(self.ik.clutch_engaged)
        self.assertEqual(self.loop.counts["feedback_recoveries"], 1)
        for sent in self.nero.sent[s0:]:  # holds the new pose, never pulls back toward q_old
            np.testing.assert_allclose(sent, self.nero.q, atol=1e-9)
        self.assertGreater(float(np.max(np.abs(self.nero.q - q_old))), math.radians(2.9))

    def test_feedback_recovery_small_displacement_keeps_following_from_new_pose(self) -> None:
        self.build()
        self.engage()
        self.run_ticks(1.0, d_base=(0, 0.05, 0))
        self.nero.follow = False
        self.stall(0.5, d_base=(0, 0.05, 0))
        s0 = len(self.nero.sent)
        self.nero.q = self.nero.q + np.radians([0.5, 0, 0, 0, 0, 0, 0])
        q_new = self.nero.q.copy()
        self.nero.stall = False
        self.run_ticks(1.5, d_base=(0, 0.05, 0))
        self.assertTrue(self.ik.clutch_engaged)
        first = self.nero.sent[s0]
        self.assertLessEqual(float(np.max(np.abs(first - q_new))), NERO_MAX_JOINT_SPEED * DT + 1e-9)
        # stays at the new pose (re-anchor settle < 3 mrad), far from the old one 8.7 mrad away
        self.assertLess(max(float(np.max(np.abs(s - q_new))) for s in self.nero.sent[s0:]), 3e-3)

    def test_home_cancelled_on_stale_feedback(self) -> None:
        self.build(q0=np.array(REST_QPOS, dtype=np.float64))
        self.assertIn("home:", self.key("h"))
        self.run_ticks(1.0)
        self.assertTrue(self.ik.homing)
        s0 = len(self.nero.sent)
        with self.assertLogs(rf.logger, "WARNING"):
            self.stall(0.5)
        self.assertFalse(self.ik.homing)
        self.assertEqual(self.loop.counts["home_cancelled"], 1)
        self.assertEqual(len(self.nero.sent), s0)
        self.nero.follow = False
        self.nero.stall = False
        s1 = len(self.nero.sent)
        self.run_ticks(1.0)
        self.assertFalse(self.ik.homing or self.ik.clutch_engaged)
        for sent in self.nero.sent[s1:]:
            np.testing.assert_allclose(sent, self.nero.q, atol=1e-9)  # no resumed home move
        self.assertLessEqual(max(self.step_ratios()), 1.0 + 1e-9)

    def test_home_starts_from_latest_feedback(self) -> None:
        self.build(q0=np.array(REST_QPOS, dtype=np.float64))
        self.nero.follow = False
        self.nero.q = self.nero.q + np.radians([4.0, 0, 0, -3.0, 0, 0, 0])  # moved since the last command
        self.run_ticks(0.2)
        s0 = len(self.nero.sent)
        self.assertIn("home:", self.key("h"))
        np.testing.assert_allclose(self.ik._q, self.nero.q)
        self.run_ticks(0.2)
        first = self.nero.sent[s0]
        self.assertLessEqual(float(np.max(np.abs(first - self.nero.q))), NERO_MAX_JOINT_SPEED * DT + 1e-9)

    def test_home_refused_on_stale_feedback(self) -> None:
        self.build(q0=np.array(REST_QPOS, dtype=np.float64))
        self.stall(0.2)
        self.assertIn("stale Nero feedback", self.key("h"))
        self.assertFalse(self.ik.homing)


class FailStopTest(Rig):
    def test_ik_exception_stops_without_command(self) -> None:
        self.build()
        self.engage()
        self.run_ticks(0.5, d_base=(0, 0.03, 0))
        s0, h0 = len(self.nero.sent), len(self.orca.sent)
        with mock.patch.object(self.ik, "solve", side_effect=RuntimeError("boom")), \
                self.assertLogs(rf.logger, "ERROR"):
            self.assertFalse(self.run_ticks(0.5, d_base=(0, 0.06, 0)))
        self.assertIsInstance(self.loop.failure, RuntimeError)
        self.assertEqual((len(self.nero.sent), len(self.orca.sent)), (s0, h0))
        self.assertFalse(self.loop.tick())  # stays stopped
        self.assertEqual((len(self.nero.sent), len(self.orca.sent)), (s0, h0))

    def test_device_send_exception_stops(self) -> None:
        self.build()
        self.engage()
        s0 = len(self.nero.sent)
        with mock.patch.object(self.nero, "send_q", side_effect=OSError("CAN down")), \
                self.assertLogs(rf.logger, "ERROR"):
            self.assertFalse(self.run_ticks(0.5, d_base=(0, 0.06, 0)))
        self.assertFalse(self.loop.tick())
        self.assertEqual(len(self.nero.sent), s0)

    def test_viewer_error_stops_before_any_further_step(self) -> None:
        """H2-ORCA-READBACK-RACE-01: a viewer-thread exception (``viewer_error``) stops the loop:
        no further IK step, read or command, also when it arrives inside a tick."""
        self.build()
        self.engage()
        self.run_ticks(0.5, d_base=(0, 0.03, 0))
        s0, h0 = len(self.nero.sent), len(self.orca.sent)
        cmd0 = self.sink._nero_cmd.copy()
        err = OSError("viewer idle refresh failed")
        self.sink.viewer_error = err
        with mock.patch.object(self.sink, "dispatch_action", side_effect=AssertionError("dispatched")) as disp, \
                mock.patch.object(self.sink._orca, "refresh", side_effect=AssertionError("read")) as orca_read, \
                self.assertLogs(rf.logger, "ERROR"):
            self.assertFalse(self.run_ticks(0.5, d_base=(0, 0.06, 0)))
            self.assertFalse(self.loop.tick())  # stays stopped
        disp.assert_not_called()
        orca_read.assert_not_called()
        self.assertIs(self.loop.failure, err)
        self.assertFalse(self.sink.hand_send_enabled)
        np.testing.assert_array_equal(self.sink._nero_cmd, cmd0)
        self.assertEqual((len(self.nero.sent), len(self.orca.sent)), (s0, h0))

    def test_viewer_error_during_a_tick_skips_its_dispatch(self) -> None:
        self.build()
        self.engage()
        s0 = len(self.nero.sent)
        real_refresh = self.sink._orca.refresh

        def refresh():  # the viewer thread fails while this tick reads the hand
            deg = real_refresh()
            self.sink.viewer_error = OSError("viewer idle refresh failed")
            return deg

        with mock.patch.object(self.sink._orca, "refresh", side_effect=refresh), \
                mock.patch.object(self.sink, "dispatch_action", side_effect=AssertionError("dispatched")) as disp, \
                self.assertLogs(rf.logger, "ERROR"):
            self.assertFalse(self.run_ticks(0.2, d_base=(0, 0.06, 0)))
        disp.assert_not_called()
        self.assertIsInstance(self.loop.failure, OSError)
        self.assertEqual(len(self.nero.sent), s0)

    def test_tracker_client_exception_holds(self) -> None:
        """TrackerArmSource.run turns a client exception into a hold (invalidate)."""
        import threading

        self.build()
        self.engage()
        self.client.next = RuntimeError("socket")
        stop = threading.Event()
        calls = []
        real_step = self.source.step

        def step():
            calls.append(1)
            if len(calls) >= 3:
                stop.set()
            return real_step()

        with mock.patch.object(self.source, "step", side_effect=step), \
                mock.patch.object(self.sink, "invalidate_arm_input", wraps=self.sink.invalidate_arm_input) as inv, \
                self.assertLogs("tracker.arm_source", "ERROR"):
            self.source.run(stop, hz=1000.0)
        self.assertGreaterEqual(inv.call_count, 1)
        self.assertFalse(self.source.valid)

    def test_shutdown_item_stops(self) -> None:
        from orca_teleop.pipeline import _SHUTDOWN

        self.build()
        s0 = len(self.nero.sent)
        self.actions.put(_SHUTDOWN)
        self.assertFalse(self.loop.tick())
        self.assertEqual(len(self.nero.sent), s0)


class SimModeTest(Rig):
    def test_all_sim_runs_profile(self) -> None:
        """All-sim real_follow (dry run): no devices touched, clutch gated the same way."""
        self.build("sim", "sim")
        self.assertFalse(self.nero.enabled)
        self.engage()
        self.run_ticks(1.0, d_base=(0, 0.05, 0))
        self.assertGreater(self.ik._target[1] - self.ik._rest_ee[1], 0.03)
        self.assertEqual(self.nero.sent, [])


def tearDownModule() -> None:
    for cls in (LimitsTest,):
        rep = getattr(cls, "report", None)
        if rep:
            print(f"\n[{cls.__name__}] " + ", ".join(f"{k}={v:.4g}" for k, v in rep.items()))


if __name__ == "__main__":
    unittest.main()
