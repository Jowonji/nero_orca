"""Position-first arm mode (tracker Pick & Place): rotation shaping, hand home presets, workspace box,
reach guard, recenter / clutch / home. Real MuJoCo model, simulated clock, wrist_axis target."""

from __future__ import annotations

import math
import types
import unittest
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

import arm_ik
from arm_ik import (
    HAND_HOMES,
    NeroArmIK,
    RotationShaping,
    WristPositionMirror,
    position_first_options,
)

DT = 1 / 15
LO = np.array([s["sim_lower"] for s in arm_ik.JOINTS])
HI = np.array([s["sim_upper"] for s in arm_ik.JOINTS])


def rot(axis: str, deg: float) -> np.ndarray:
    return Rotation.from_euler(axis, deg, degrees=True).as_matrix()


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(Rotation.from_matrix(a @ b.T).magnitude())


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import mujoco

        from combined_sink import SCENE_XML

        cls.mujoco = mujoco
        cls.model = mujoco.MjModel.from_xml_path(str(SCENE_XML))

    def setUp(self) -> None:
        self.t = 1000.0
        patcher = mock.patch.object(arm_ik, "time", types.SimpleNamespace(perf_counter=lambda: self.t))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.data = self.mujoco.MjData(self.model)
        self.mirror = WristPositionMirror()
        self.p0 = np.array([-0.40, 0.10, 0.30])
        self.r0 = rot("z", 10) @ np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])  # arbitrary mount

    def make(self, **kw) -> NeroArmIK:
        kw.setdefault("home", "level")  # most cases below were measured on the level home
        opts = position_first_options(**kw)
        ik = NeroArmIK(self.model, ik_target="wrist_axis", **opts)
        ik.capture_rest_ee(self.data)
        ik.robot_frame_hold_s = 0.0
        return ik

    def drive(self, ik, seconds, pos, r=None, record=None):
        n = int(round(seconds / DT))
        for _ in range(n):
            self.t += DT
            self.mirror.update_robot_pose(pos, self.r0 if r is None else r, 1)
            q = ik.solve(self.data, self.mirror.snapshot())
            if record is not None:
                record.append(q)
        return ik._q.copy()

    def assert_ee_still(self, ik, qs, q_ref, pos_tol=5e-4, rot_tol=0.1) -> None:
        """No visible motion: every commanded pose keeps the reference EE pose (the redundant DoF may
        still settle slowly toward home: joint steps stay tiny)."""
        p_ref, r_ref = self.achieved(ik, q_ref)
        for q in qs:
            p, r = self.achieved(ik, q)
            self.assertLess(float(np.linalg.norm(p - p_ref)), pos_tol)
            self.assertLess(angle_deg(r, r_ref), rot_tol)
        if len(qs) > 1:
            self.assertLess(float(np.abs(np.diff(np.array([q_ref, *qs]), axis=0)).max()), math.radians(0.5))

    def achieved(self, ik, q=None):
        d = self.mujoco.MjData(self.model)
        d.qpos[:7] = ik._q if q is None else q
        self.mujoco.mj_kinematics(self.model, d)
        return ik.ee_pose(d)


class RotationShapingTest(Base):
    def test_options_validate(self) -> None:
        with self.assertRaises(ValueError):
            RotationShaping(gain=-0.1)
        with self.assertRaises(ValueError):
            RotationShaping(axes=("roll", "twist"))
        with self.assertRaises(ValueError):
            RotationShaping(deadband_deg=-1)
        with self.assertRaises(ValueError):
            RotationShaping(max_speed_deg=0)
        self.assertTrue(RotationShaping().passthrough)
        with self.assertRaises(ValueError):  # shaping needs the 6-DoF solver
            NeroArmIK(self.model, rotation=RotationShaping(gain=0.0))
        with self.assertRaises(ValueError):
            NeroArmIK(self.model, reach_guard=True)
        with self.assertRaises(ValueError):
            position_first_options("sideways")
        with self.assertRaises(ValueError):  # the table guard is a reach-guard condition
            NeroArmIK(self.model, track_orientation=True, table=arm_ik.TableGuard())

    def test_hand_axes_follow_the_home(self) -> None:
        level = self.make()
        np.testing.assert_allclose(level._rest_rot @ level._hand_axes_local, np.diag([-1.0, 1.0, 1.0]), atol=0.03)
        down = self.make(home="down45")
        roll = (down._rest_rot @ down._hand_axes_local)[:, 0]
        np.testing.assert_allclose(roll, [-math.sqrt(0.5), 0.0, -math.sqrt(0.5)], atol=0.03)  # forward-down

    def test_gain_zero_holds_the_home_orientation_through_rotation_and_motion(self) -> None:
        ik = self.make()
        home_rot = ik.ee_rotation_target
        self.drive(ik, 0.5, self.p0)
        moves = [([0.0, 0.0, 0.0], rot("z", 40)), ([0.06, -0.15, 0.10], rot("x", -35) @ rot("y", 25)),
                 ([-0.08, 0.20, -0.07], rot("y", 60))]
        for move, r in moves:
            self.drive(ik, 3.0, self.p0 + move, r @ self.r0)
            pos, cur = self.achieved(ik)
            self.assertLess(angle_deg(home_rot, cur), 0.5)
            self.assertLess(angle_deg(home_rot, ik.ee_rotation_target), 1e-9)
            np.testing.assert_allclose(ik._target - ik._rest_ee, move, atol=2e-3)
            self.assertLess(float(np.linalg.norm(pos - ik._target)), 2e-3)
            self.assertTrue(np.all(ik._q >= LO - 1e-9) and np.all(ik._q <= HI + 1e-9))

    def _shaped(self, rotation: RotationShaping, r_in: np.ndarray) -> np.ndarray:
        ik = self.make(rotation=rotation)
        self.drive(ik, 0.5, self.p0)
        self.drive(ik, 4.0, self.p0, r_in @ self.r0)
        return ik.ee_rotation_target @ ik._rest_rot.T  # base-frame delta applied to the hand

    def test_axis_mask_gain_and_deadband(self) -> None:
        # Level home: roll = robot -X, pitch = +Y, yaw = +Z (base frame).
        both = rot("x", 20) @ rot("z", 30)
        only_yaw = self._shaped(RotationShaping(gain=1.0, axes=("yaw",)), both)
        rv = Rotation.from_matrix(only_yaw).as_rotvec()
        self.assertAlmostEqual(abs(rv[0]) + abs(rv[1]), 0.0, delta=math.radians(0.5))
        self.assertGreater(abs(math.degrees(rv[2])), 20.0)
        half = self._shaped(RotationShaping(gain=0.5), rot("z", 30))
        self.assertAlmostEqual(math.degrees(Rotation.from_matrix(half).magnitude()), 15.0, delta=0.5)
        small = self._shaped(RotationShaping(gain=1.0, deadband_deg=10.0), rot("y", 8))
        self.assertLess(math.degrees(Rotation.from_matrix(small).magnitude()), 1e-6)
        past = self._shaped(RotationShaping(gain=1.0, deadband_deg=10.0), rot("y", 25))
        self.assertAlmostEqual(math.degrees(Rotation.from_matrix(past).magnitude()), 15.0, delta=0.5)

    def test_rotation_speed_limit(self) -> None:
        ik = self.make(rotation=RotationShaping(gain=1.0, max_speed_deg=30.0))
        self.drive(ik, 0.5, self.p0)
        start = ik.ee_rotation_target
        self.drive(ik, 8 * DT, self.p0, rot("z", 60) @ self.r0)
        self.assertLessEqual(angle_deg(ik.ee_rotation_target, start), 30.0 * 8 * DT + 1e-6)
        self.assertGreater(angle_deg(ik.ee_rotation_target, start), 30.0 * 7 * DT)


class WorkspaceReachTest(Base):
    def test_preset_boxes_and_speed_limits(self) -> None:
        ik = self.make()
        lvl = HAND_HOMES["level"]
        np.testing.assert_allclose(ik._clamp_lo, lvl.workspace_lo)
        np.testing.assert_allclose(ik._clamp_hi, lvl.workspace_hi)
        self.assertEqual(ik._max_ee_speed, arm_ik.POSITION_FIRST_MAX_EE_SPEED)
        with self.assertRaises(ValueError):
            NeroArmIK(self.model, track_orientation=True, workspace=((0.05, -0.1, -0.1), (0.1, 0.1, 0.1)))

    def lows(self, ik, q=None, data=None):
        d = self.mujoco.MjData(self.model)
        d.qpos[:] = (self.data if data is None else data).qpos
        d.qpos[:7] = ik._q if q is None else q
        self.mujoco.mj_kinematics(self.model, d)
        return ik._table_lows(d)

    def test_table_guard_stops_the_arm_and_lets_fingers_touch(self) -> None:
        """Driving far below the table: protected parts keep the clearance, finger segments stop
        within finger_clearance; down30 and down45 bring the fingertips onto the table."""
        guard = arm_ik.TableGuard()
        finger_low = {}
        for name in HAND_HOMES:
            ik = self.make(home=name)
            self.drive(ik, 0.5, self.p0)
            self.drive(ik, 6.0, self.p0 + [0.0, 0.0, -0.5])
            self.assertTrue(ik.reach_limited, name)
            low_p, low_f = self.lows(ik)
            self.assertGreaterEqual(low_p, guard.z + guard.clearance - 1e-6, name)
            self.assertGreaterEqual(low_f, guard.z + guard.finger_clearance - 1e-6, name)
            finger_low[name] = low_f
        for name in ("down30", "down45"):
            self.assertLess(finger_low[name], 0.0, name)  # fingers reach the table (touch allowed)

    def test_table_guard_follows_the_live_hand_and_the_actual_arm(self) -> None:
        """Curled fingers (live Orca state) let the arm go lower; an arm hanging below its command
        (sim sag / tracking error) stops it higher."""
        def floor(setup) -> float:
            ik = self.make(home="down45")
            setup(ik)
            self.drive(ik, 0.5, self.p0)
            self.drive(ik, 6.0, self.p0 + [0.0, 0.0, -0.5])
            return float(ik._target[2])
        def curl(ik) -> None:
            for f in "imrp":
                for j, deg in (("mcp", 90.0), ("pip", 90.0)):
                    jid = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_JOINT, f"orca_right_{f}-{j}")
                    self.data.qpos[self.model.jnt_qposadr[jid]] = math.radians(deg)
        open_z = floor(lambda ik: None)
        self.setUp()
        curled_z = floor(curl)
        self.assertLess(curled_z, open_z - 0.01)
        self.setUp()
        orig = NeroArmIK._ik_guarded
        def sagging(ik_self, data, goal, dt):  # the "actual" arm hangs 3 deg lower at J2
            saved = data.qpos[:7].copy()
            data.qpos[:7] = ik_self._q + np.array([0.0, math.radians(3.0), 0, 0, 0, 0, 0])
            try:
                return orig(ik_self, data, goal, dt)
            finally:
                data.qpos[:7] = saved
        with mock.patch.object(NeroArmIK, "_ik_guarded", sagging):
            sag_z = floor(lambda ik: None)
        self.assertGreater(sag_z, open_z + 0.005)

    def test_unreachable_goal_stops_at_the_edge_without_losing_orientation(self) -> None:
        ik = self.make()
        home_rot = ik.ee_rotation_target
        self.drive(ik, 0.5, self.p0)
        qs: list[np.ndarray] = []
        # forward + up corner: inside the box, outside the fixed-orientation reach
        self.drive(ik, 4.0, self.p0 + [-0.10, 0.25, 0.20], record=qs)
        self.assertTrue(ik.reach_limited)
        pos, cur = self.achieved(ik)
        self.assertLess(float(np.linalg.norm(pos - ik._target)), arm_ik.REACH_POS_TOL + 1e-9)
        self.assertLess(angle_deg(home_rot, cur), math.degrees(arm_ik.REACH_ROT_TOL) + 1e-6)
        steps = np.abs(np.diff(np.array(qs), axis=0)).max()
        self.assertLessEqual(steps, arm_ik.POSITION_FIRST_MAX_JOINT_SPEED * DT + 1e-9)
        self.assertTrue(np.all(ik._q >= LO - 1e-9) and np.all(ik._q <= HI + 1e-9))
        before = ik._target.copy()
        self.drive(ik, 2.0, self.p0 + [0.0, 0.10, 0.05])  # back inside: follows again
        self.assertFalse(ik.reach_limited)
        np.testing.assert_allclose(ik._target - ik._rest_ee, [0.0, 0.10, 0.05], atol=2e-3)
        self.assertGreater(float(np.linalg.norm(ik._target - before)), 0.05)

    def test_joint_margin_is_kept_at_the_box_faces(self) -> None:
        """Back corners (near the base) pull J4 / J6 onto their limits; the guard stops 5 deg short."""
        for corner in ([0.10, 0.0, -0.09], [0.10, 0.25, 0.20]):
            ik = self.make()
            self.drive(ik, 0.5, self.p0)
            self.drive(ik, 5.0, self.p0 + corner)
            margin = np.minimum(ik._q - ik._lo, ik._hi - ik._q)
            self.assertGreaterEqual(float(margin.min()), arm_ik.REACH_JOINT_MARGIN - 1e-6, corner)
            self.assertTrue(ik.reach_limited)
            self.assertLess(float(np.linalg.norm(ik._target - ik._rest_ee - corner)), 0.06)

    def test_slides_along_the_reach_edge(self) -> None:
        ik = self.make()
        self.drive(ik, 0.5, self.p0)
        self.drive(ik, 4.0, self.p0 + [-0.10, 0.25, 0.20])
        y0 = ik._target[1]
        self.drive(ik, 4.0, self.p0 + [-0.10, 0.0, 0.20])  # still pushing forward/up, moving sideways
        self.assertLess(ik._target[1] - ik._rest_ee[1], 0.02)
        self.assertGreater(y0 - ik._target[1], 0.15)

    def test_reach_guard_never_reports_a_missed_target_inside_the_box(self) -> None:
        """Sweep the box: every accepted target is met (pos 5 mm, palm 2 deg), joints within limits."""
        ik = self.make()
        home_rot = ik.ee_rotation_target
        self.drive(ik, 0.5, self.p0)
        lo, hi = ik._clamp_lo, ik._clamp_hi
        rng = np.random.default_rng(3)
        for _ in range(25):
            self.drive(ik, 2.0, self.p0 + lo + rng.random(3) * (hi - lo))
            pos, cur = self.achieved(ik)
            self.assertLess(float(np.linalg.norm(pos - ik._target)), 0.006)
            self.assertLess(angle_deg(home_rot, cur), 2.1)
            self.assertTrue(np.all(ik._q >= LO - 1e-9) and np.all(ik._q <= HI + 1e-9))


class RecenterClutchHomeTest(Base):
    def test_recenter_keeps_the_arm_and_moves_the_reference(self) -> None:
        ik = self.make()
        ik.robot_frame_hold_s = 1.0
        self.drive(ik, 1.5, self.p0)
        self.drive(ik, 3.0, self.p0 + [0.0, 0.15, 0.0])
        q_before = ik._q.copy()
        target_before = ik._target.copy()
        ik.recenter()
        qs: list[np.ndarray] = []
        far = self.p0 + [0.0, -0.20, 0.10]  # hand somewhere else entirely when re-anchoring
        self.drive(ik, 1.5, far, record=qs)
        self.assert_ee_still(ik, qs, q_before)
        np.testing.assert_allclose(ik._target, target_before, atol=1e-12)
        self.drive(ik, 3.0, far + [0.0, 0.0, 0.05])  # relative motion from the new reference
        np.testing.assert_allclose(ik._target - target_before, [0.0, 0.0, 0.05], atol=2e-3)

    def test_recenter_at_the_wall_restores_headroom(self) -> None:
        ik = self.make()
        self.drive(ik, 0.5, self.p0)
        self.drive(ik, 3.0, self.p0 + [0.0, 0.40, 0.0])  # y wall at +25 cm
        self.assertAlmostEqual(ik._target[1] - ik._rest_ee[1], 0.25, places=6)
        ik.recenter()
        self.drive(ik, 0.5, self.p0)  # hand brought back while the arm stays at the wall
        self.assertAlmostEqual(ik._target[1] - ik._rest_ee[1], 0.25, places=6)
        self.drive(ik, 3.0, self.p0 + [0.0, -0.10, 0.0])
        self.assertAlmostEqual(ik._target[1] - ik._rest_ee[1], 0.15, delta=2e-3)

    def test_clutch_open_ignores_input_and_reengages_without_a_jump(self) -> None:
        ik = self.make()
        self.drive(ik, 0.5, self.p0)
        self.drive(ik, 3.0, self.p0 + [0.05, 0.0, 0.05])
        q_hold = ik._q.copy()
        ik.set_clutch(False)
        self.assertFalse(ik.clutch_engaged)
        qs: list[np.ndarray] = []
        self.drive(ik, 2.0, self.p0 + [-0.3, 0.3, 0.3], record=qs)
        np.testing.assert_allclose(np.array(qs), np.repeat(q_hold[None], len(qs), 0), atol=1e-12)
        self.assertTrue(ik.holding)
        ik.set_clutch(True)
        qs.clear()
        self.drive(ik, 1.0, self.p0 + [-0.3, 0.3, 0.3], record=qs)  # re-engaged at the far place: no jump
        self.assert_ee_still(ik, qs, q_hold)
        self.drive(ik, 3.0, self.p0 + [-0.3, 0.2, 0.3])
        np.testing.assert_allclose(ik._target - ik._rest_ee, [0.05, -0.10, 0.05], atol=2e-3)

    def test_home_returns_slowly_in_joint_space_then_reanchors(self) -> None:
        ik = self.make()
        self.drive(ik, 0.5, self.p0)
        self.drive(ik, 3.0, self.p0 + [0.08, -0.2, 0.15])
        ik.start_home()
        self.assertTrue(ik.homing and ik.holding)
        qs = [ik._q.copy()]
        self.drive(ik, 6.0, self.p0 + [0.3, 0.3, 0.3], record=qs)  # input ignored while homing
        steps = np.abs(np.diff(np.array(qs), axis=0)).max()
        self.assertLessEqual(steps, arm_ik.HOME_JOINT_SPEED * DT + 1e-9)
        self.assertFalse(ik.homing)
        np.testing.assert_allclose(ik._q, ik.home_q, atol=1e-9)
        np.testing.assert_allclose(ik._target, ik._rest_ee, atol=1e-12)
        self.drive(ik, 2.0, self.p0 + [0.3, 0.3, 0.3] + [0.0, 0.05, 0.0])  # re-anchored at home
        np.testing.assert_allclose(ik._target - ik._rest_ee, [0.0, 0.05, 0.0], atol=2e-3)


class OrcaWristIndependenceTest(Base):
    def test_orca_wrist_angle_does_not_move_the_arm_in_position_first(self) -> None:
        j = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_JOINT, arm_ik.ORCA_WRIST_JOINT)
        adr = int(self.model.jnt_qposadr[j])
        still = self.make()
        moved = NeroArmIK(self.model, ik_target="wrist_axis", **position_first_options("level"))
        data_moved = self.mujoco.MjData(self.model)
        moved.capture_rest_ee(data_moved)
        moved.robot_frame_hold_s = 0.0
        angles = [0.0] * 10 + [35.0] * 20 + [-65.0] * 20 + [20.0] * 20
        for i, deg in enumerate(angles):
            self.t += DT
            self.mirror.update_robot_pose(self.p0 + (0 if i < 5 else 1) * np.array([-0.08, 0.2, -0.08]), rot("z", 30) @ self.r0, 1)
            data_moved.qpos[adr] = math.radians(deg)
            np.testing.assert_allclose(moved.solve(data_moved, self.mirror.snapshot()),
                                       still.solve(self.data, self.mirror.snapshot()), atol=1e-9)
        self.assertGreater(float(np.max(np.abs(still._q - still.home_q))), 0.05)


class SimFollowCliTest(unittest.TestCase):
    """tracker.sim_follow: mode options and the c / r / h keys."""

    def parse(self, *argv):
        import argparse

        from tracker import sim_follow

        parser = argparse.ArgumentParser()
        for flag in ("--orientation", "--position-first"):
            parser.add_argument(flag, action="store_true")
        parser.add_argument("--hand-home", default=None)
        parser.add_argument("--rot-gain", type=float, default=None)
        parser.add_argument("--rot-axes", default=None)
        parser.add_argument("--rot-deadband", type=float, default=None)
        parser.add_argument("--rot-max-speed", type=float, default=None)
        parser.add_argument("--workspace", type=float, nargs=6, default=None)
        args = parser.parse_args(list(argv))
        parser.error = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        return sim_follow.arm_options(args, parser)

    def test_modes(self) -> None:
        self.assertEqual(self.parse(), ("position", {}))
        self.assertEqual(self.parse("--orientation"), ("6dof", {}))  # unchanged 6-DoF
        mode, opts = self.parse("--position-first")
        self.assertEqual(mode, "position-first")
        self.assertEqual(opts["rotation"], RotationShaping(gain=0.0))
        self.assertTrue(opts["reach_guard"] and opts["track_orientation"])
        self.assertEqual(opts["pick_pitch_deg"], 120.0)  # down30 is the default home
        self.assertEqual(opts["table"], arm_ik.TableGuard())
        _, opts = self.parse("--position-first", "--rot-gain", "0.5", "--rot-axes", "roll", "--rot-deadband", "5",
                             "--rot-max-speed", "60", "--workspace", "-5", "10", "-20", "20", "-5", "15")
        self.assertEqual(opts["rotation"], RotationShaping(0.5, ("roll",), 5.0, 60.0))
        np.testing.assert_allclose(opts["workspace"], ((-0.05, -0.20, -0.05), (0.10, 0.20, 0.15)))
        _, opts = self.parse("--orientation", "--rot-gain", "0.3")
        self.assertEqual(opts["rotation"].gain, 0.3)
        for bad in (("--orientation", "--position-first"), ("--rot-gain", "0.5"), ("--workspace", *"0 1 0 1 0 1".split()),
                    ("--position-first", "--rot-axes", "twist"), ("--hand-home", "level")):
            with self.assertRaises(ValueError, msg=bad):
                self.parse(*bad)

    def test_keys(self) -> None:
        import io
        from contextlib import redirect_stdout

        from tracker.sim_follow import KeyCommands

        calls = []
        sink = types.SimpleNamespace(set_arm_clutch=lambda e: calls.append(("clutch", e)),
                                     recenter_arm=lambda: calls.append(("recenter",)),
                                     home_arm=lambda: calls.append(("home",)))
        keys = KeyCommands(sink, None)
        with redirect_stdout(io.StringIO()):
            for k in "crCxh":
                keys.handle(k)
        self.assertEqual(calls, [("clutch", False), ("recenter",), ("clutch", True), ("clutch", True), ("home",)])
        self.assertTrue(keys.clutch_engaged)


class PickSceneTest(unittest.TestCase):
    """--scene pick: the cube is a free body after the arm's joints, reset puts it back at rest."""

    def test_scene_layout_and_object_reset(self) -> None:
        import mujoco

        from combined_sink import SCENES, CombinedNeroOrcaSink

        sink = CombinedNeroOrcaSink(control_hz=15, show_viewer=False, ik_target="wrist_axis",
                                    arm_ik_options=position_first_options(), scene_xml=SCENES["pick"])
        sink.connect()
        try:
            m, d = sink._model, sink._data
            self.assertEqual([m.joint(j).name for j in range(7)], [f"joint{i}" for i in range(1, 8)])
            free = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pick_cube_free")
            qa, va = int(m.jnt_qposadr[free]), int(m.jnt_dofadr[free])
            self.assertGreaterEqual(qa, 24)
            self.assertAlmostEqual(float(m.body("pick_cube").mass[0]), 0.06)
            with sink._lock:
                d.qpos[qa:qa + 3] += [0.1, -0.2, 0.3]
                d.qvel[va:va + 6] = 1.0
            sink.reset_scene_objects()
            np.testing.assert_allclose(d.qpos[qa:qa + 7], m.qpos0[qa:qa + 7])
            np.testing.assert_array_equal(d.qvel[va:va + 6], 0.0)
        finally:
            sink.close()


if __name__ == "__main__":
    unittest.main()
