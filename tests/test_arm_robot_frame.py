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


if __name__ == "__main__":
    unittest.main()
