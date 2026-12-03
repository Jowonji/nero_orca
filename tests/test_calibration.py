"""Tracker → Nero base calibration: rotations, X/Y yaw, pivot, persistence (synthetic data)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tracker.calibration import (
    R_UP,
    CalibrationError,
    TrackerCalibration,
    estimate_yaw,
    matrix_to_quat,
    quat_to_matrix,
    rot_z,
    rotation_angle_deg,
    solve_pivot,
    yaw_from_captures,
)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    return quat_to_matrix(q / np.linalg.norm(q))


def axis_angle(axis, deg) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * k @ k


class World:
    """A tracker map whose heading is ``map_yaw_deg`` away from the robot (truth for the tests)."""

    def __init__(self, map_yaw_deg: float) -> None:
        self.r_bw = rot_z(math.radians(map_yaw_deg)) @ R_UP
        self.r_wb = self.r_bw.T

    def move_w(self, base_move) -> np.ndarray:
        return self.r_wb @ np.asarray(base_move, dtype=float)


class RotationTest(unittest.TestCase):
    def test_quaternion_roundtrip(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(200):
            r = random_rotation(rng)
            q = matrix_to_quat(r)
            self.assertGreaterEqual(q[3], 0.0)
            np.testing.assert_allclose(quat_to_matrix(q), r, atol=1e-12)
        # near-180° rotations take the non-trace branch
        for axis in np.eye(3):
            r = axis_angle(axis, 179.9)
            np.testing.assert_allclose(quat_to_matrix(matrix_to_quat(r)), r, atol=1e-9)

    def test_up_axis(self) -> None:
        # OpenVR +y (up) → base +z; R_UP is a proper rotation
        np.testing.assert_allclose(R_UP @ [0, 1, 0], [0, 0, 1])
        self.assertAlmostEqual(np.linalg.det(R_UP), 1.0)
        self.assertAlmostEqual(rotation_angle_deg(axis_angle([0, 0, 1], 33.0)), 33.0, places=9)


class YawTest(unittest.TestCase):
    def test_recovers_map_heading(self) -> None:
        rng = np.random.default_rng(1)
        for yaw in (-170.0, -90.0, -12.5, 0.0, 47.0, 135.0, 180.0):
            w = World(yaw)
            fwd = w.move_w([-0.20, 0.0, 0.0]) + rng.normal(scale=0.003, size=3)
            right = w.move_w([0.0, 0.20, 0.0]) + rng.normal(scale=0.003, size=3)
            res = estimate_yaw(fwd, right)
            err = (math.degrees(res.yaw_rad) - yaw + 180) % 360 - 180
            self.assertLess(abs(err), 2.0, f"yaw {yaw}")
            np.testing.assert_allclose(res.r_bw @ fwd / np.linalg.norm(fwd), [-1, 0, 0], atol=0.03)
            np.testing.assert_allclose(res.r_bw @ right / np.linalg.norm(right), [0, 1, 0], atol=0.03)

    def test_vertical_part_and_imperfect_angle_tolerated(self) -> None:
        w = World(30.0)
        # forward with a 5 cm rise, right drawn 10° off square and 15 cm long
        fwd = w.move_w([-0.20, 0.0, 0.05])
        right = w.move_w([0.15 * math.sin(math.radians(10)), 0.15 * math.cos(math.radians(10)), -0.02])
        res = estimate_yaw(fwd, right)
        self.assertAlmostEqual(res.ortho_err_deg, 10.0, places=6)
        self.assertLess(abs(math.degrees(res.yaw_rad) - 30.0), 6.0)  # split between the two moves
        self.assertAlmostEqual(res.residual_deg, 5.0, places=6)
        self.assertGreater(res.forward_vertical_share, 0.2)

    def test_rejects_bad_moves(self) -> None:
        w = World(0.0)
        good_f, good_r = w.move_w([-0.2, 0, 0]), w.move_w([0, 0.2, 0])
        with self.assertRaisesRegex(CalibrationError, "at least"):
            estimate_yaw(w.move_w([-0.05, 0, 0]), good_r)
        with self.assertRaisesRegex(CalibrationError, "vertical"):
            estimate_yaw(good_f, w.move_w([0, 0.1, 0.2]))
        with self.assertRaisesRegex(CalibrationError, "left"):
            estimate_yaw(good_f, w.move_w([0, -0.2, 0]))  # moved to the robot's left
        with self.assertRaisesRegex(CalibrationError, "apart"):
            estimate_yaw(good_f, w.move_w([-0.15, 0.1, 0]))


class YawFromCapturesTest(unittest.TestCase):
    def test_wrist_point_removes_hand_turn_error(self) -> None:
        """The hand turns 50° about the wrist while carried right: the tracker origin bends the
        measured direction, the wrist point does not."""
        w = World(-96.0)
        t_th = np.array([0.0, -0.02, 0.07])  # wrist 7 cm behind (horizontal) and 2 cm below the tracker
        wrist0 = np.array([0.1, 1.0, 0.3])
        r_start = axis_angle([0, 1, 0], 10)
        r_turned = axis_angle([0, 1, 0], 60) @ axis_angle([1, 0, 0], 8)  # ~50° turn
        wrists = [wrist0, wrist0 + w.move_w([-0.2, 0, 0]), wrist0, wrist0 + w.move_w([0, 0.2, 0])]
        rots = [r_start, r_start, r_start, r_turned]
        captures = [(c - r @ t_th, r) for c, r in zip(wrists, rots)]  # tracker poses
        res, ret = yaw_from_captures(captures, t_th)
        self.assertAlmostEqual(math.degrees(res.yaw_rad), -96.0, places=6)
        self.assertAlmostEqual(ret, 0.0, places=9)
        naive, _ = yaw_from_captures(captures, np.zeros(3))
        self.assertGreater(abs(math.degrees(naive.yaw_rad) + 96.0), 3.0)

    def test_needs_four_captures(self) -> None:
        with self.assertRaises(CalibrationError):
            yaw_from_captures([(np.zeros(3), np.eye(3))] * 3, np.zeros(3))


class PivotTest(unittest.TestCase):
    def _samples(self, t_th, centre, n=300, noise=0.0, seed=2):
        rng = np.random.default_rng(seed)
        base = random_rotation(rng)
        rots, pos = [], []
        for i in range(n):
            # wrist flexion ±40° and deviation ±20° about the (fixed) wrist centre
            r = axis_angle([1, 0, 0], 40 * math.sin(i / 15)) @ axis_angle([0, 0, 1], 20 * math.cos(i / 23)) @ base
            rots.append(r)
            pos.append(centre - r @ t_th + rng.normal(scale=noise, size=3))
        return np.array(pos), np.array(rots)

    def test_recovers_offset(self) -> None:
        t_th = np.array([0.02, -0.07, 0.03])
        centre = np.array([0.4, 1.1, -0.3])
        p, r = self._samples(t_th, centre, noise=0.001)
        res = solve_pivot(p, r)
        np.testing.assert_allclose(res.t_th, t_th, atol=0.004)
        np.testing.assert_allclose(res.pivot_w, centre, atol=0.004)
        self.assertLess(res.rms_m, 0.003)
        self.assertGreater(res.rotation_span_deg, 40)

    def test_uncertainty_grows_when_rotation_is_small(self) -> None:
        t_th = np.array([-0.019, 0.062, -0.009])
        p, r = self._samples(t_th, np.zeros(3), n=1800, noise=0.002)
        big = solve_pivot(p, r)
        # same noise, rotations shrunk to ~40 %: same residual, larger offset uncertainty
        rng = np.random.default_rng(9)
        base = r[0]
        small_r = []
        for i in range(1800):
            small_r.append(axis_angle([1, 0, 0], 16 * math.sin(i / 15)) @ axis_angle([0, 0, 1], 8 * math.cos(i / 23)) @ base)
        small_r = np.array(small_r)
        small_p = -np.einsum("nij,j->ni", small_r, t_th) + rng.normal(scale=0.002, size=(1800, 3))
        small = solve_pivot(small_p, small_r, min_span_deg=10)
        self.assertAlmostEqual(small.rms_m, big.rms_m, delta=0.001)
        self.assertGreater(small.max_std_m, 2 * big.max_std_m)
        self.assertEqual(big.t_std.shape, (3,))
        # the estimate lies within a few sigma of the truth
        self.assertLess(float(np.max(np.abs(big.t_th - t_th) / big.t_std)), 5.0)

    def test_rejects_too_little_rotation_or_data(self) -> None:
        p, r = self._samples(np.array([0, -0.05, 0]), np.zeros(3), n=300)
        with self.assertRaisesRegex(CalibrationError, "rotated"):
            solve_pivot(p[:3].repeat(10, axis=0), r[:3].repeat(10, axis=0))
        with self.assertRaisesRegex(CalibrationError, "samples"):
            solve_pivot(p[:5], r[:5])

    def test_moving_forearm_shows_in_residual(self) -> None:
        t_th = np.array([0.0, -0.06, 0.02])
        p, r = self._samples(t_th, np.zeros(3))
        p = p + np.linspace(0, 0.08, len(p))[:, None] * np.array([1.0, 0, 0])  # forearm slid 8 cm
        self.assertGreater(solve_pivot(p, r).rms_m, 0.01)


class CalibrationApplyTest(unittest.TestCase):
    def test_wrist_in_base(self) -> None:
        w = World(-63.0)
        calib = TrackerCalibration(yaw_rad=math.radians(-63.0), t_th=np.array([0.0, -0.08, 0.02]))
        rng = np.random.default_rng(3)
        r_wt = random_rotation(rng)
        p_wt = np.array([0.3, 1.0, 0.2])
        xyz, rot = calib.wrist_in_base(p_wt, matrix_to_quat(r_wt))
        np.testing.assert_allclose(xyz, w.r_bw @ (p_wt + r_wt @ calib.t_th), atol=1e-12)
        np.testing.assert_allclose(rot, w.r_bw @ r_wt, atol=1e-12)
        # a pure base-frame translation of the hand shows up 1:1, unscaled
        calib.translation_scale = 0.5  # read by the IK, never applied here
        xyz2, _ = calib.wrist_in_base(p_wt + w.move_w([-0.1, 0.05, 0.02]), matrix_to_quat(r_wt))
        np.testing.assert_allclose(xyz2 - xyz, [-0.1, 0.05, 0.02], atol=1e-12)

    def test_mount_rotation_cancels_in_relative_orientation(self) -> None:
        """The IK follows R_t·R_0ᵀ: identical for the tracker and for any frame rigid with the hand."""
        rng = np.random.default_rng(4)
        calib = TrackerCalibration(yaw_rad=0.7)
        mount = random_rotation(rng)  # tracker → hand
        r0, r1 = random_rotation(rng), random_rotation(rng)
        _, b0 = calib.wrist_in_base(np.zeros(3), matrix_to_quat(r0))
        _, b1 = calib.wrist_in_base(np.zeros(3), matrix_to_quat(r1))
        np.testing.assert_allclose(b1 @ b0.T, (b1 @ mount) @ (b0 @ mount).T, atol=1e-12)

    def test_wrist_point_stays_put_when_rotating_about_it(self) -> None:
        calib = TrackerCalibration(yaw_rad=0.3, t_th=np.array([0.01, -0.07, 0.02]))
        centre_w = np.array([0.2, 1.0, 0.1])
        out = []
        for deg in (-40, 0, 35):
            r_wt = axis_angle([1, 0, 0], deg) @ axis_angle([0, 1, 0], 20)
            out.append(calib.wrist_in_base(centre_w - r_wt @ calib.t_th, matrix_to_quat(r_wt))[0])
        np.testing.assert_allclose(out[0], out[1], atol=1e-12)
        np.testing.assert_allclose(out[2], out[1], atol=1e-12)

    def test_save_load_roundtrip(self) -> None:
        rng = np.random.default_rng(5)
        calib = TrackerCalibration(serial="ABC", yaw_rad=-1.234, t_th=np.array([0.01, -0.07, 0.02]),
                                   r_tn=random_rotation(rng), translation_scale=0.8, mount="back of right hand",
                                   quality={"pivot": {"rms_mm": 3.1}})
        with tempfile.TemporaryDirectory() as d:
            path = calib.save(Path(d) / "sub" / "tracker.yaml")
            back = TrackerCalibration.load(path)
            with self.assertRaisesRegex(CalibrationError, "no tracker calibration"):
                TrackerCalibration.load(Path(d) / "missing.yaml")
        self.assertEqual(back.serial, "ABC")
        self.assertAlmostEqual(back.yaw_rad, calib.yaw_rad, places=12)
        np.testing.assert_allclose(back.t_th, calib.t_th)
        np.testing.assert_allclose(back.r_tn, calib.r_tn, atol=1e-12)
        self.assertEqual(back.translation_scale, 0.8)
        self.assertEqual(back.quality["pivot"]["rms_mm"], 3.1)
        with self.assertRaises(CalibrationError):
            TrackerCalibration.from_dict({"version": 2, "yaw_deg": 0})


if __name__ == "__main__":
    unittest.main()
