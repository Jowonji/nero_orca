"""H2-TABLE-CLEARANCE-01 / -HOME-02: the table guard with the *commanded* hand (fingers + wrist, the ghost) as
well as the real hand feedback. FakeNero / FakeOrca on a scripted clock (``tests.test_real_follow``
rig), and the read-only SDK drivers on a virtual CAN bus / fake servo port for the no-write check.
No hardware, no network."""

from __future__ import annotations

import math
import time
import unittest
from unittest import mock

import numpy as np

import combined_sink
from tests.h0_fakes import ServoSerial, VirtualReadOnlyNero
from tests.test_h0_integration import EntryRig, contextlib_exit, tearDownModule  # noqa: F401
from tests.test_real_follow import DT, FAKE_TABLE_Z, Rig, hand_with
from tracker import real_follow as rf

LINES = np.array([rf.REAL_CLEARANCE, rf.REAL_FINGER_CLEARANCE])  # protected / fingers, over the table
NEUTRAL_WRIST = -8.0  # the SDK v2 neutral wrist (the fake hand's feedback)


class CommandHandRig(Rig):
    def ghost_lows(self) -> np.ndarray:
        """Table lows of the command ghost (arm command + hand command in force), over the table."""
        import mujoco

        sink = self.sink
        fk = mujoco.MjData(sink._model)
        fk.qpos[:] = sink._data.qpos
        fk.qpos[:7] = sink._nero_cmd
        hand = sink._last_hand.data
        for jid, adr in sink._orca_qpos_adr.items():
            fk.qpos[adr] = math.radians(sink._wrist_deg() if jid == "wrist" else float(hand.get(jid) or 0.0))
        mujoco.mj_kinematics(sink._model, fk)
        return np.array(self.ik._table_lows(fk)) - FAKE_TABLE_Z

    def feedback_lows(self) -> np.ndarray:
        return np.array(self.cmd_lows(self.sink._nero_cmd, self.sink._data.qpos)) - FAKE_TABLE_Z

    def glove(self, seconds: float, wrist: float, d_base=(0, 0, 0), **fingers) -> list[np.ndarray]:
        """Glove hand (+ glove wrist, as ``OrcaWristFromGlove`` sets it) every tick; ghost lows per tick."""
        hand = hand_with(self.cfg, **fingers)
        lows = []
        for _ in range(int(round(seconds / DT))):
            self.sink.set_orca_wrist(wrist)
            self.run_ticks(DT, d_base=d_base, hand=hand)
            lows.append(self.ghost_lows())
        return lows

    def at_finger_line(self) -> None:
        """Engage, glove = the real hand's pose, and push the arm down to the finger line."""
        self.build()
        self.glove(0.2, NEUTRAL_WRIST)
        self.engage()
        self.glove(3.0, NEUTRAL_WRIST, d_base=(0, 0, -0.30))
        low = self.ghost_lows()
        self.assertAlmostEqual(low[1], rf.REAL_FINGER_CLEARANCE, delta=0.002)  # the arm stopped at the line
        self.assertEqual(self.sink.hand_table_holds, 0)

    def assert_never_worse(self, lows, start) -> None:
        """Under a line, a part may not go lower than it already was (the existing guard rule)."""
        prev = np.asarray(start)
        for low in lows:
            for k in (0, 1):
                if low[k] < LINES[k] - 1e-9:
                    self.assertGreaterEqual(low[k], prev[k] - 1e-9, f"ghost part {k} went lower under its line")
            prev = low


class CommandHandIntrusionTest(CommandHandRig):
    def test_safe_feedback_but_commanded_hand_intrudes(self) -> None:
        """Reproduction: the real hand (feedback) stays open and clear, the glove flexes the wrist and
        curls the fingers at the finger line. Before the fix the ghost (and the hand command) went
        through the table; now the hand command in force is kept and the ghost never goes under."""
        self.at_finger_line()
        start, q_line = self.ghost_lows(), self.sink._nero_cmd.copy()
        lows = self.glove(1.5, 30.0, d_base=(0, 0, -0.30), index_mcp=90.0, middle_mcp=90.0, ring_mcp=90.0)
        self.assertTrue(self.sink.hand_table_held)
        self.assertGreater(self.loop.counts["hand_table_hold"], 10)
        self.assertGreaterEqual(min(low[1] for low in lows), rf.REAL_FINGER_CLEARANCE - 1e-6)
        self.assertGreaterEqual(min(low[0] for low in lows), rf.REAL_CLEARANCE - 1e-6)
        self.assert_never_worse(lows, start)
        self.assertAlmostEqual(self.sink._wrist_deg(), NEUTRAL_WRIST, places=9)  # the wrist command held too
        self.assertGreaterEqual(self.feedback_lows()[1], rf.REAL_FINGER_CLEARANCE - 1e-6)  # real hand is clear
        self.assertGreaterEqual(min(self.feedback_lows()), 0.0)
        np.testing.assert_allclose(self.sink._nero_cmd[:], q_line, atol=0.02)  # the arm did not dive either

        # the same glove commands without the command-hand check (the pre-fix path): through the table
        self.sink._command_hand_guard = False
        self.sink._arm_ik.set_table_hand(None)
        self.sink._hand_target = None
        old = self.glove(0.5, 30.0, d_base=(0, 0, -0.30), index_mcp=90.0, middle_mcp=90.0, ring_mcp=90.0)
        self.assertLess(min(low[1] for low in old), 0.0)
        self.__class__.report = {"held_finger_low_mm": min(low[1] for low in lows) * 1000,
                                 "prefix_finger_low_mm": min(low[1] for low in old) * 1000,
                                 "held_ticks": self.loop.counts["hand_table_hold"]}

    def test_wrist_alone_and_fingers_alone_with_the_arm_fixed(self) -> None:
        """Clutch open (arm command fixed): a wrist-only or finger-only command that lowers the hand
        under its line is held; commands that keep the clearance (or raise the hand) are taken."""
        self.at_finger_line()
        self.assertIn("OPEN", self.key("c"))
        q_fixed = self.sink._nero_cmd.copy()
        start = self.ghost_lows()

        lows = self.glove(0.6, 30.0)  # wrist alone, flexing toward the table
        self.assertTrue(self.sink.hand_table_held)
        self.assertAlmostEqual(self.sink._wrist_deg(), NEUTRAL_WRIST, places=9)
        lows += self.glove(0.6, NEUTRAL_WRIST, index_mcp=100.0, middle_mcp=100.0)  # fingers alone
        self.assertTrue(self.sink.hand_table_held)
        self.assertAlmostEqual(self.sink._last_hand.data["index_mcp"], hand_with(self.cfg).data["index_mcp"])
        self.assert_never_worse(lows, start)
        self.assertGreaterEqual(min(low[1] for low in lows), rf.REAL_FINGER_CLEARANCE - 1e-6)

        holds = self.sink.hand_table_holds
        raised = self.glove(0.6, -30.0)  # wrist alone, lifting the fingers: taken
        self.assertFalse(self.sink.hand_table_held)
        self.assertAlmostEqual(self.sink._wrist_deg(), -30.0, places=9)
        self.assertGreater(raised[-1][1], start[1] + 0.01)
        self.glove(0.6, -30.0, index_mcp=60.0)  # a finger curl that stays clear from there: taken
        self.assertFalse(self.sink.hand_table_held)
        self.assertAlmostEqual(self.sink._last_hand.data["index_mcp"], 60.0)
        self.assertEqual(self.sink.hand_table_holds, holds)
        self.assertGreaterEqual(self.ghost_lows()[1], rf.REAL_FINGER_CLEARANCE - 1e-6)
        np.testing.assert_allclose(self.sink._nero_cmd, q_fixed)  # the arm never moved

    def test_normal_approach_and_grasp_pass(self) -> None:
        """A grasp shape taken high above the table is accepted, the arm then approaches until the
        *commanded* fingers reach their line (the open real hand is still higher), and opening the
        hand there is accepted: no hold anywhere on this path."""
        self.build()
        self.glove(0.2, NEUTRAL_WRIST)
        self.engage()
        grasp = {"index_mcp": 60.0, "index_pip": 60.0, "middle_mcp": 60.0, "middle_pip": 60.0,
                 "thumb_mcp": 50.0, "thumb_dip": 40.0}
        high = self.glove(1.0, 15.0, **grasp)
        self.assertEqual(self.sink.hand_table_holds, 0)
        self.assertAlmostEqual(self.sink._wrist_deg(), 15.0, places=9)
        self.assertGreater(high[-1][1], 0.05)
        lows = self.glove(4.0, 15.0, d_base=(0, 0, -0.30), **grasp)  # approach with the grasp shape
        self.assertEqual(self.sink.hand_table_holds, 0)
        self.assertAlmostEqual(lows[-1][1], rf.REAL_FINGER_CLEARANCE, delta=0.002)  # reached its line
        self.assertGreaterEqual(min(low[1] for low in lows), rf.REAL_FINGER_CLEARANCE - 1e-6)
        self.assertGreaterEqual(min(low[0] for low in lows), rf.REAL_CLEARANCE - 1e-6)
        self.assertGreater(self.feedback_lows()[1], rf.REAL_FINGER_CLEARANCE + 0.005)  # stopped by the command hand
        self.glove(0.6, NEUTRAL_WRIST, d_base=(0, 0, -0.30))  # open the hand at the line: taken
        self.assertEqual(self.sink.hand_table_holds, 0)
        self.assertAlmostEqual(self.sink._last_hand.data["index_mcp"], hand_with(self.cfg).data["index_mcp"])

    def test_glove_hold_keeps_the_command_in_force(self) -> None:
        """Glove lost (existing 0.5 s hold): no hand command is sent and no new one is taken; the
        ghost keeps the last taken command and the guard keeps using it."""
        self.at_finger_line()
        taken = dict(self.sink._last_hand.data)
        self.run_ticks(1.0, d_base=(0, 0, -0.30))  # no glove commands
        self.assertEqual(self.loop.glove_state, "HOLD")
        self.assertFalse(self.sink.hand_send_enabled)
        self.assertEqual(dict(self.sink._last_hand.data), taken)
        self.assertGreaterEqual(self.ghost_lows()[1], rf.REAL_FINGER_CLEARANCE - 1e-6)

    def test_no_hand_command_before_the_first_glove_command(self) -> None:
        """Before any glove command the hand is not sent: the command in force is the real hand itself,
        so the guard and the ghost use the feedback pose (no unsent neutral hand)."""
        self.build()
        self.engage()
        self.run_ticks(2.0, d_base=(0, 0, -0.30))
        self.assertEqual(self.loop.glove_state, "none")
        self.assertEqual(self.orca.sent if hasattr(self.orca, "sent") else [], [])
        np.testing.assert_allclose(self.ghost_lows(), self.feedback_lows(), atol=1e-9)
        self.assertAlmostEqual(self.ghost_lows()[1], rf.REAL_FINGER_CLEARANCE, delta=0.002)


# H2-TABLE-CLEARANCE-HOME-02: review counterexample (datasets/h1/review_h2_table_clearance_01/repro_home_hand.py)
HOME_Q0 = np.array([-1.59214089, 1.34692022, -1.66180610, 2.12930171, -0.73139428, 0.90157527, -0.81208916])
HOME_TABLE_Z = -0.01  # the measured table top
HOME_WRIST = 15.67471
HOME_FINGERS = dict(index_mcp=18.14574, index_pip=77.79952, middle_mcp=52.64281, middle_pip=63.70558,
                    ring_mcp=68.67740, ring_pip=98.91004, pinky_mcp=95.69455, pinky_pip=28.17922)


class HomeTableTest(CommandHandRig):
    """Home (h) with the command-hand guard: the hand command in force is kept for the whole move and
    every home step is checked against the table (real hand and commanded hand)."""

    def over_table(self, lows) -> np.ndarray:  # rig lows are relative to FAKE_TABLE_Z
        return np.asarray(lows) + FAKE_TABLE_Z - HOME_TABLE_Z

    def start(self) -> None:
        self.build(nero_mode="shadow", q0=HOME_Q0, table_z=HOME_TABLE_Z)
        self.nero.follow = False
        self.glove(0.2, NEUTRAL_WRIST)

    def test_counterexample_new_hand_during_home_does_not_intrude(self) -> None:
        """The review counterexample: Home passes its path check, then the glove sends a new hand. The
        hand command in force is kept until Home ends: no intrusion, Home completes."""
        self.start()
        taken = dict(self.sink._last_hand.data)
        self.assertIsNone(rf.home_path_refusal(self.sink))
        self.sink.set_arm_clutch(False)
        self.sink.home_arm()
        lows, during = [], []
        while self.ik.homing and len(lows) < 200:
            lows += self.glove(DT, HOME_WRIST, **HOME_FINGERS)
            during.append(dict(self.sink._last_hand.data))
        self.assertFalse(self.ik.homing)
        np.testing.assert_allclose(self.sink._nero_cmd, self.ik.home_q, atol=1e-9)  # Home completed
        self.assertTrue(all(h == taken for h in during))  # no new glove target during Home
        self.assertEqual(self.loop.counts["home_table_cancelled"], 0)
        over = self.over_table(lows)
        self.assertGreaterEqual(over[:, 1].min(), rf.REAL_FINGER_CLEARANCE - 1e-6)
        self.assertGreaterEqual(over[:, 0].min(), rf.REAL_CLEARANCE - 1e-6)
        after = self.glove(1.0, HOME_WRIST, **HOME_FINGERS)  # after Home: the normal hand gate decides
        self.assertGreaterEqual(self.over_table(after)[:, 1].min(), rf.REAL_FINGER_CLEARANCE - 1e-6)
        self.__class__.report = {**getattr(self.__class__, "report", {}),
                                 "home_counterexample_finger_low_mm": float(over[:, 1].min() * 1000),
                                 "home_counterexample_table_z_finger_mm": float((over[:, 1].min() + HOME_TABLE_Z) * 1000)}

    def test_home_path_refused_for_the_commanded_hand(self) -> None:
        """The counterexample hand taken *before* h: the straight path is clear for the real hand but
        not for the commanded one, so h is refused (no home move starts)."""
        self.start()
        self.glove(0.4, HOME_WRIST, **HOME_FINGERS)
        self.assertFalse(self.sink.hand_table_held)  # taken at the start pose
        reason = rf.home_path_refusal(self.sink)
        self.assertIsNotNone(reason)
        self.assertIn("commanded hand", reason)
        out = self.key("h")
        self.assertFalse(self.ik.homing, out)

    def test_normal_home_completes(self) -> None:
        """From the finger line with the glove hand = the real hand, h returns home with no cancel and
        no hold, the hand command unchanged."""
        self.at_finger_line()
        self.assertIn("OPEN", self.key("c"))
        taken = dict(self.sink._last_hand.data)
        self.key("h")
        self.assertTrue(self.ik.homing)
        start = self.ghost_lows()
        lows = []
        while self.ik.homing and len(lows) < 300:
            lows += self.glove(DT, NEUTRAL_WRIST)
        self.assertFalse(self.ik.homing)
        np.testing.assert_allclose(self.sink._nero_cmd, self.ik.home_q, atol=1e-9)
        self.assertEqual(self.loop.counts["home_table_cancelled"], 0)
        self.assertEqual(self.sink.hand_table_holds, 0)
        self.assertEqual(dict(self.sink._last_hand.data), taken)
        self.assert_never_worse(lows, start)

    def test_real_hand_change_during_home_cancels(self) -> None:
        """The real hand itself flexes during Home (feedback, not a command): the next home step that
        would take the hand lower under its line is not applied, Home is cancelled, the clutch stays
        open and later input is not applied at once."""
        self.start()
        self.assertIsNone(rf.home_path_refusal(self.sink))
        self.sink.set_arm_clutch(False)
        self.sink.home_arm()
        self.glove(0.2, NEUTRAL_WRIST)
        self.assertTrue(self.ik.homing)
        self.orca.deg.update({"wrist": HOME_WRIST, **HOME_FINGERS})  # the hand moves on its own
        feedback = []
        for _ in range(150):
            q_before = self.sink._nero_cmd.copy()
            self.glove(DT, NEUTRAL_WRIST)
            feedback.append((self.cmd_lows(q_before, self.sink._data.qpos),
                             self.cmd_lows(self.sink._nero_cmd, self.sink._data.qpos)))
            if not self.ik.homing:
                break
        self.assertFalse(self.ik.homing)
        self.assertEqual(self.loop.counts["home_table_cancelled"], 1)
        self.assertEqual(self.ik.home_table_cancels, 1)
        self.assertGreater(float(np.max(np.abs(self.sink._nero_cmd - self.ik.home_q))), 1e-3)  # stopped short
        rows = np.array(feedback) - HOME_TABLE_Z  # (tick, before/after, part) over the table
        for k, line in ((0, rf.REAL_CLEARANCE), (1, rf.REAL_FINGER_CLEARANCE)):
            below = rows[:, 1, k] < line - 1e-9
            self.assertTrue(np.all(rows[below, 1, k] >= rows[below, 0, k] - 1e-9), f"a home step lowered part {k}")
        self.assertFalse(self.ik.clutch_engaged)
        q_stop = self.sink._nero_cmd.copy()
        self.glove(1.0, NEUTRAL_WRIST, d_base=(0, 0.1, -0.2))  # clutch open: the arm stays
        np.testing.assert_allclose(self.sink._nero_cmd, q_stop)
        self.__class__.report = {**getattr(self.__class__, "report", {}),
                                 "home_cancel_finger_low_mm": float(rows[:, 1, 1].min() * 1000)}


class CommandHandShadowNoWriteTest(EntryRig):
    """shadow/shadow with the read-only SDK drivers: glove commands that the guard holds still send
    nothing. CAN frames from this process 0, Feetech instructions READ only."""

    def test_hand_holds_in_shadow_send_nothing(self) -> None:
        from orca_core import OrcaJointPositions

        self.feed()
        ser = ServoSerial()
        patches = [mock.patch.object(combined_sink, "ReadOnlyAgxNero", VirtualReadOnlyNero), *self.orca_spy(ser)]
        import queue

        with contextlib_exit(patches):
            # line near the hand at the start pose (REST): fingers +28.9 cm over z = 0 → table at +25 cm
            sink = rf.make_sink("shadow", "shadow", 0.25, nero_can=self.channel, orca_model_path=self.hand)
            try:
                sink.connect()
                actions: queue.Queue = queue.Queue()
                loop = rf.RealFollow(sink, actions)
                neutral = {j: float(v) for j, v in sink._hand_config.neutral_position.items()}
                for _ in range(12):
                    sink.set_orca_wrist(35.0)
                    actions.put(OrcaJointPositions({**neutral, "index_mcp": 100.0, "middle_mcp": 100.0}))
                    self.assertTrue(loop.tick())
                    time.sleep(0.01)
                self.assertGreater(loop.counts["dispatch"], 5)
                self.assertGreater(loop.counts["hand_table_hold"], 5)
                self.assertTrue(sink.hand_send_enabled)  # the glove is live: only the guard held the hand
            finally:
                sink.close()
        self.assertEqual(ser.instructions(), {2})  # READ only
        self.assert_bus_silent()

    def test_home_in_shadow_sends_nothing(self) -> None:
        """h in shadow/shadow with glove commands arriving: the home steps and the held hand send
        nothing (CAN frames 0, Feetech READ only)."""
        from orca_core import OrcaJointPositions
        import queue

        self.feed()
        ser = ServoSerial()
        patches = [mock.patch.object(combined_sink, "ReadOnlyAgxNero", VirtualReadOnlyNero), *self.orca_spy(ser)]
        with contextlib_exit(patches):
            sink = rf.make_sink("shadow", "shadow", -0.01, nero_can=self.channel, orca_model_path=self.hand)
            try:
                sink.connect()
                actions: queue.Queue = queue.Queue()
                loop = rf.RealFollow(sink, actions)
                neutral = {j: float(v) for j, v in sink._hand_config.neutral_position.items()}
                for _ in range(3):  # live read-only arm feedback first
                    self.assertTrue(loop.tick())
                    time.sleep(0.02)
                self.assertIsNone(rf.home_path_refusal(sink))
                sink.home_arm()
                for _ in range(12):
                    sink.set_orca_wrist(HOME_WRIST)
                    actions.put(OrcaJointPositions({**neutral, **HOME_FINGERS}))
                    self.assertTrue(loop.tick())
                    time.sleep(0.01)
                self.assertGreater(loop.counts["dispatch"], 5)
                self.assertTrue(sink._arm_ik.homing)  # still on its way (0.5 rad/s)
            finally:
                sink.close()
        self.assertEqual(ser.instructions(), {2})  # READ only
        self.assert_bus_silent()


if __name__ == "__main__":
    unittest.main()
