"""NeroArmIK robot-frame input (calibrated tracker): no camera mapping/metric_scale, re-anchoring on
epoch change and invalidation, settle hold. Runs the real MuJoCo model on a simulated clock."""

from __future__ import annotations

import math
import types
import unittest
from unittest import mock

import numpy as np

import arm_ik
from arm_ik import NeroArmIK, WristPositionMirror


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def perf_counter(self) -> float:
        return self.t


def rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class RobotFrameTest(unittest.TestCase):
    DT = 1 / 15

    @classmethod
    def setUpClass(cls) -> None:
        import mujoco

        from combined_sink import SCENE_XML

        cls.mujoco = mujoco
        cls.model = mujoco.MjModel.from_xml_path(str(SCENE_XML))

    def setUp(self) -> None:
        self.clock = FakeClock()
        patcher = mock.patch.object(arm_ik, "time", types.SimpleNamespace(perf_counter=self.clock.perf_counter))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.data = self.mujoco.MjData(self.model)
        self.mirror = WristPositionMirror()

    def make_ik(self, orient: bool = False) -> NeroArmIK:
        ik = NeroArmIK(self.model, track_orientation=orient)
        ik.capture_rest_ee(self.data)
        return ik

    def tick(self, ik, seconds, feed=None):
        """Tick at 15 Hz; ``feed(t)`` updates the mirror before each tick."""
        t_end = self.clock.t + seconds
        while self.clock.t < t_end - 1e-9:
            self.clock.t += self.DT
            if feed is not None:
                feed()
            ik.solve(self.data, self.mirror.snapshot())

    def target_delta(self, ik) -> np.ndarray:
        return ik._target - ik._rest_ee

    def test_offset_is_the_base_frame_displacement_unscaled(self) -> None:
        ik = self.make_ik()
        start = np.array([-0.4, 0.1, 0.3])
        move = np.array([-0.06, 0.04, 0.05])  # forward, right, up in base axes
        self.mirror.update_robot_pose(start, None, epoch=1)
        self.tick(ik, 0.2)
        self.assertTrue(ik.holding)
        self.tick(ik, 1.0, lambda: self.mirror.update_robot_pose(start, None, epoch=1))  # settle hold
        self.assertFalse(ik.holding)
        self.tick(ik, 3.0, lambda: self.mirror.update_robot_pose(start + move, None, epoch=1))
        # metric_scale (glove/camera path) must not apply, nor the camera axis swap
        self.assertNotEqual(ik.metric_scale, 1.0)
        np.testing.assert_allclose(self.target_delta(ik), move, atol=2e-3)

    def test_robot_frame_scale(self) -> None:
        ik = self.make_ik()
        ik.robot_frame_scale = 0.5
        ik.robot_frame_hold_s = 0.0
        start = np.array([-0.4, 0.1, 0.3])
        self.mirror.update_robot_pose(start, None, 1)
        self.tick(ik, 0.2)
        self.tick(ik, 3.0, lambda: self.mirror.update_robot_pose(start + [0.0, 0.1, 0.0], None, 1))
        np.testing.assert_allclose(self.target_delta(ik), [0.0, 0.05, 0.0], atol=2e-3)

    def test_epoch_change_reanchors_without_jump_and_holds(self) -> None:
        ik = self.make_ik()
        ik.robot_frame_hold_s = 1.0
        p = np.array([-0.4, 0.1, 0.3])
        self.mirror.update_robot_pose(p, None, 1)
        self.tick(ik, 1.2, lambda: self.mirror.update_robot_pose(p, None, 1))
        self.tick(ik, 2.0, lambda: self.mirror.update_robot_pose(p + [0, 0.05, 0], None, 1))
        before = ik._target.copy()
        # relocalised: the same physical hand now reads 30 cm away, new epoch
        jumped = p + [0.3, -0.2, 0.1]
        self.mirror.update_robot_pose(jumped, None, 2)
        self.tick(ik, 0.1)
        self.assertTrue(ik.holding)
        # settling drift during the hold must not move the arm either
        self.tick(ik, 0.9, lambda: self.mirror.update_robot_pose(jumped + [0.006, 0, 0], None, 2))
        np.testing.assert_allclose(ik._target, before, atol=1e-9)
        self.tick(ik, 3.0, lambda: self.mirror.update_robot_pose(jumped + [0.006, 0, 0.04], None, 2))
        np.testing.assert_allclose(ik._target - before, [0, 0, 0.04], atol=2e-3)

    def test_invalidation_reanchors_even_with_same_epoch_and_short_gap(self) -> None:
        ik = self.make_ik()
        ik.robot_frame_hold_s = 0.0
        p = np.array([-0.4, 0.1, 0.3])
        self.mirror.update_robot_pose(p, None, 1)
        self.tick(ik, 2.0, lambda: self.mirror.update_robot_pose(p, None, 1))
        before = ik._target.copy()
        # a stale gap shorter than one control tick: invalidate + recover between two solve() calls
        self.mirror.invalidate()
        self.mirror.update_robot_pose(p + [0.2, 0, 0], None, 1)
        self.tick(ik, 2.0, lambda: self.mirror.update_robot_pose(p + [0.2, 0, 0], None, 1))
        np.testing.assert_allclose(ik._target, before, atol=1e-9)

    def test_invalid_input_holds(self) -> None:
        ik = self.make_ik()
        ik.robot_frame_hold_s = 0.0
        p = np.array([-0.4, 0.1, 0.3])
        self.mirror.update_robot_pose(p, None, 1)
        self.tick(ik, 2.0, lambda: self.mirror.update_robot_pose(p, None, 1))
        q = ik._q.copy()
        self.mirror.update_robot_pose([np.nan, 0, 0], None, 1)  # non-finite → invalidated
        self.assertIsNone(self.mirror.snapshot())
        self.tick(ik, 1.0)
        np.testing.assert_allclose(ik._q, q)
        self.assertTrue(ik.holding)

    def test_orientation_follows_base_frame_delta(self) -> None:
        ik = self.make_ik(orient=True)
        ik.robot_frame_hold_s = 0.0
        p = np.array([-0.4, 0.1, 0.3])
        r0 = rot_z(10) @ np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])  # arbitrary mount
        self.mirror.update_robot_pose(p, r0, 1)
        self.tick(ik, 1.0, lambda: self.mirror.update_robot_pose(p, r0, 1))
        rest = ik.ee_rotation_target
        self.tick(ik, 4.0, lambda: self.mirror.update_robot_pose(p, rot_z(20) @ r0, 1))
        delta = ik.ee_rotation_target @ rest.T
        np.testing.assert_allclose(delta, rot_z(20), atol=0.02)


class WristAxisTargetTest(RobotFrameTest):
    """``ik_target="wrist_axis"``: the target is the Orca wrist joint's anchor with the orientation of
    the body that carries it, so the Orca wrist angle does not move the target or the arm."""

    def make_ik(self, orient: bool = False) -> NeroArmIK:
        ik = NeroArmIK(self.model, track_orientation=orient, ik_target="wrist_axis")
        ik.capture_rest_ee(self.data)
        return ik

    def wrist(self) -> tuple[int, int]:
        j = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_JOINT, arm_ik.ORCA_WRIST_JOINT)
        return j, int(self.model.jnt_qposadr[j])

    def achieved(self, ik) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[:7] = ik._q
        self.mujoco.mj_forward(self.model, self.data)
        return ik.ee_pose(self.data)

    def test_target_is_the_wrist_anchor_for_every_wrist_angle(self) -> None:
        ik = self.make_ik(orient=True)
        j, adr = self.wrist()
        self.data.qpos[:7] = ik.home_q
        poses = []
        for deg in (0.0, 30.0, -50.0, 35.0, -65.0):
            self.data.qpos[adr] = math.radians(deg)
            self.mujoco.mj_forward(self.model, self.data)
            pos, rot = ik.ee_pose(self.data)
            np.testing.assert_allclose(pos, self.data.xanchor[j], atol=1e-9)  # on the wrist axis
            poses.append((pos, rot))
        for pos, rot in poses[1:]:
            np.testing.assert_allclose(pos, poses[0][0], atol=1e-12)
            np.testing.assert_allclose(rot, poses[0][1], atol=1e-12)

    def test_orca_wrist_angle_does_not_move_the_arm(self) -> None:
        # Counterpart of the Carpals case, where a +30 deg Orca wrist made the IK cancel it
        # (J7 -40 deg, J2 +12 deg) to keep the hand pose.
        # Two identical IKs on the same input; only one hand's Orca wrist moves.
        _, adr = self.wrist()
        still, moved = self.make_ik(orient=True), NeroArmIK(self.model, track_orientation=True, ik_target="wrist_axis")
        data_moved = self.mujoco.MjData(self.model)
        moved.capture_rest_ee(data_moved)
        still.robot_frame_hold_s = moved.robot_frame_hold_s = 0.0
        p, r0 = np.array([-0.4, 0.1, 0.3]), np.eye(3)
        self.mirror.update_robot_pose(p, r0, 1)
        angles = [0.0] * 10 + [30.0] * 15 + [-50.0] * 15 + [35.0] * 15 + [-65.0] * 15
        for i, deg in enumerate(angles):
            self.clock.t += self.DT
            if i >= 5:
                self.mirror.update_robot_pose(p + [0.03, -0.02, 0.04], rot_z(15) @ r0, 1)
            data_moved.qpos[adr] = math.radians(deg)
            q_still = still.solve(self.data, self.mirror.snapshot())
            q_moved = moved.solve(data_moved, self.mirror.snapshot())
            np.testing.assert_allclose(q_moved, q_still, atol=1e-9)
        self.assertGreater(float(np.max(np.abs(q_still - still.home_q))), 0.05)  # the arm did move

    def test_reaches_position_and_orientation_targets_within_limits(self) -> None:
        ik = self.make_ik(orient=True)
        ik.robot_frame_hold_s = 0.0
        p, r0 = np.array([-0.4, 0.1, 0.3]), np.eye(3)
        self.mirror.update_robot_pose(p, r0, 1)
        self.tick(ik, 0.5, lambda: self.mirror.update_robot_pose(p, r0, 1))
        from scipy.spatial.transform import Rotation

        lo = np.array([s["sim_lower"] for s in arm_ik.JOINTS])
        hi = np.array([s["sim_upper"] for s in arm_ik.JOINTS])
        for move, rot in (([-0.08, 0.0, 0.0], rot_z(0)), ([0.0, 0.10, 0.05], rot_z(25)),
                          ([0.05, -0.08, -0.06], Rotation.from_euler("y", 20, degrees=True).as_matrix()),
                          ([0.0, 0.0, 0.0], Rotation.from_euler("x", -25, degrees=True).as_matrix())):
            self.tick(ik, 4.0, lambda: self.mirror.update_robot_pose(p + move, rot @ r0, 1))
            pos, cur = self.achieved(ik)
            self.assertLess(float(np.linalg.norm(pos - ik._target)), 2e-3)
            err = Rotation.from_matrix(ik.ee_rotation_target @ cur.T).magnitude()
            self.assertLess(math.degrees(err), 1.0)
            np.testing.assert_allclose(ik._target - ik._rest_ee, move, atol=2e-3)
            self.assertTrue(np.all(ik._q >= lo - 1e-9) and np.all(ik._q <= hi + 1e-9))

    def test_carpals_remains_the_default_and_pick_mode_rejects_wrist_axis(self) -> None:
        self.assertEqual(NeroArmIK(self.model).ik_target, "carpals")
        with self.assertRaises(ValueError):
            NeroArmIK(self.model, pick_place=True, ik_target="wrist_axis")
        with self.assertRaises(ValueError):
            NeroArmIK(self.model, ik_target="flange")


if __name__ == "__main__":
    unittest.main()
