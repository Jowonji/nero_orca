"""Orca wrist flexion from the glove hand vs the tracker forearm (gravity-referenced, method A-grav)."""

from __future__ import annotations

import io
import math
import unittest
from contextlib import redirect_stdout

import numpy as np
from scipy.spatial.transform import Rotation

from tracker.calibration import TrackerCalibration
from tracker.wrist_flex import (
    ORCA_WRIST_LIMITS_DEG,
    ForearmCalibration,
    WristFlexEstimator,
    forearm_from_lift,
    hand_sin_elevation,
    solve_flexion,
)

# Tracker strapped to the forearm with an arbitrary fixed rotation C (tracker frame in forearm frame).
C = Rotation.from_euler("xyz", [25, -70, 140], degrees=True).as_matrix()
CAL = ForearmCalibration(C.T @ [1.0, 0, 0], C.T @ [0, 1.0, 0])  # forearm x = axis, y = dorsal


def forearm_world(yaw=0.0, pitch=0.0, roll=0.0) -> np.ndarray:
    """Forearm frame in the OpenVR world (y up): x = elbow→wrist, y = dorsal, z = flexion axis.
    Level and palm down at zero; ``pitch`` raises the wrist end, ``roll`` turns the thumb up."""
    base = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    r = (Rotation.from_euler("y", yaw, degrees=True) * Rotation.from_euler("z", pitch, degrees=True)
         * Rotation.from_euler("x", roll, degrees=True))
    return r.as_matrix() @ base


def sample(theta_deg, **pose) -> tuple[np.ndarray, float]:
    """(tracker orientation, glove hand sin-elevation) for a wrist extension ``theta_deg``."""
    r_wf = forearm_world(**pose)
    t = math.radians(theta_deg)
    hand_world = r_wf @ np.array([math.cos(t), math.sin(t), 0.0])
    return r_wf @ C, float(hand_world[1])


class WristFlexTest(unittest.TestCase):
    def test_recovers_flexion_in_observable_poses(self) -> None:
        for pose in ({}, {"yaw": 130}, {"pitch": 20}, {"pitch": -25, "yaw": -60}, {"roll": 30}, {"roll": -35, "pitch": 10}):
            for theta in (-50.0, -20.0, 0.0, 15.0, 30.0):
                if abs(pose.get("pitch", 0.0) + theta) > 55.0:
                    continue  # hand near vertical: unobservable by design (see the hold test)
                est = WristFlexEstimator(CAL)
                est._theta = math.radians(theta * 0.7)  # continuity reference near the truth
                r, s = sample(theta, **pose)
                got = est.target_deg(r, s)
                self.assertIsNotNone(got, (pose, theta))
                self.assertAlmostEqual(got, -theta, places=6, msg=(pose, theta))  # Orca + = flexion

    def test_holds_when_the_hand_points_near_vertical(self) -> None:
        est = WristFlexEstimator(CAL)
        r, s = sample(30.0, pitch=35)  # hand 65° up: its height barely changes with flexion
        self.assertIsNone(est.target_deg(r, s))

    def test_holds_when_the_forearm_is_rolled_thumb_up(self) -> None:
        est = WristFlexEstimator(CAL)
        r, s = sample(0.0)
        est.update(r, s, 1.0)
        r, s = sample(20.0)
        self.assertAlmostEqual(est.update(r, s, 1.0), -20.0, places=6)
        r, s = sample(-40.0, roll=80)  # flexion now moves the hand sideways: unobservable
        self.assertAlmostEqual(est.update(r, s, 1.0), -20.0, places=9)
        self.assertTrue(est.holding)
        self.assertLess(est.sensitivity, est.min_sensitivity)
        self.assertEqual(est.counts["held_unobservable"], 1)

    def test_neutral_offset_gain_limits_and_rate(self) -> None:
        cal = ForearmCalibration(CAL.axis_t, CAL.dorsal_t, theta0_rad=math.radians(-4.5))
        est = WristFlexEstimator(cal, gain=1.0, max_speed_deg=100.0)
        r, s = sample(-4.5)  # the glove reads -4.5 with the wrist straight
        self.assertAlmostEqual(est.target_deg(r, s), 0.0, places=6)
        r, s = sample(-50.0)  # strong flexion: clamp to the Orca flexion limit
        cmd = [est.update(r, s, 0.1) for _ in range(10)]
        self.assertAlmostEqual(cmd[0], 10.0, places=6)  # 100 deg/s from 0
        self.assertAlmostEqual(cmd[-1], ORCA_WRIST_LIMITS_DEG[1], places=6)
        est2 = WristFlexEstimator(cal, gain=0.5, max_speed_deg=1e9)
        r, s = sample(35.5)
        self.assertAlmostEqual(est2.update(r, s, 0.1), -20.0, places=6)

    def test_soft_deadband_and_flexion_cap(self) -> None:
        est = WristFlexEstimator(CAL, gain=0.6, deadband_deg=10.0, max_speed_deg=1e9, limits_deg=(-65.0, 20.0))
        for theta, want in ((-8.0, 0.0), (8.0, 0.0), (-10.0, 0.0), (-30.0, 12.0), (25.0, -9.0)):
            est._theta = math.radians(theta * 0.7)
            r, s = sample(theta)
            self.assertAlmostEqual(est.target_deg(r, s), want, places=6, msg=theta)
            self.assertAlmostEqual(est.raw_deg, -theta, places=6)
        self.assertAlmostEqual(est.forearm_elev_deg, 0.0, places=6)  # level forearm
        r, s = sample(-50.0)  # strong flexion: 0.6 * 40 = 24 → capped at +20
        self.assertAlmostEqual(est.update(r, s, 0.1), 20.0, places=6)

    def test_missing_input_holds_and_none_before_first_estimate(self) -> None:
        est = WristFlexEstimator(CAL, max_speed_deg=1e9)
        self.assertIsNone(est.update(None, 0.1, 0.1))
        r, s = sample(10.0)
        self.assertAlmostEqual(est.update(r, s, 0.1), -10.0, places=6)
        self.assertAlmostEqual(est.update(r, None, 0.1), -10.0, places=9)
        self.assertAlmostEqual(est.update(np.full((3, 3), np.nan), s, 0.1), -10.0, places=9)
        self.assertEqual(est.counts["held_input"], 3)

    def test_solve_flexion_follows_the_previous_root(self) -> None:
        # level, palm down: a_y = 0, n_y = 1 → sin e = sin θ has roots θ and π − θ
        t1, _ = solve_flexion(0.0, 1.0, math.sin(0.3), prev=0.0)
        t2, _ = solve_flexion(0.0, 1.0, math.sin(0.3), prev=2.8)
        self.assertAlmostEqual(t1, 0.3, places=9)
        self.assertAlmostEqual(t2, math.pi - 0.3, places=9)

    def test_forearm_from_lift_recovers_the_axes(self) -> None:
        r_n = forearm_world(yaw=40) @ C  # palm flat on the table
        # elbow lifted with the palm fixed: forearm rotates about the flexion axis (forearm z),
        # the wrist end goes down relative to the elbow → negative pitch of the elbow→wrist axis
        lifts = [Rotation.from_rotvec(np.radians(-a) * (C.T @ [0, 0, 1.0])).as_rotvec() for a in np.linspace(0, 35, 60)]
        lifts = np.array(lifts) + np.random.default_rng(0).normal(0, 0.002, (60, 3))
        axis, dorsal = forearm_from_lift(r_n, lifts)
        np.testing.assert_allclose(axis, CAL.axis_t, atol=0.01)
        np.testing.assert_allclose(dorsal, CAL.dorsal_t, atol=0.01)

    def test_hand_sin_elevation_from_rokoko_positions(self) -> None:
        p = np.zeros((21, 3))
        p[9] = [0.08, -0.08, 0.0]  # middle MCP 45° below the wrist (y up)
        self.assertAlmostEqual(hand_sin_elevation(p), -math.sqrt(0.5), places=9)
        self.assertIsNone(hand_sin_elevation(np.zeros((21, 3))))

    def test_calibration_round_trip_keeps_the_forearm_block(self) -> None:
        cal = TrackerCalibration(serial="S", forearm=ForearmCalibration(CAL.axis_t, CAL.dorsal_t, 0.1, "t").to_dict())
        back = TrackerCalibration.from_dict(cal.to_dict())
        fc = ForearmCalibration.from_dict(back.forearm)
        np.testing.assert_allclose(fc.axis_t, CAL.axis_t, atol=1e-12)
        self.assertAlmostEqual(fc.theta0_rad, 0.1, places=12)
        self.assertNotIn("forearm", TrackerCalibration(serial="S").to_dict())

    def test_stale_yaw_captures_are_not_recomputed_with_a_new_offset(self) -> None:
        from tracker.calibrate import _recompute_yaw_with_wrist

        caps = [{"p": [0.0, 0.0, 0.0], "q_xyzw": [0, 0, 0, 1]}] * 4
        cal = TrackerCalibration(yaw_rad=0.5, t_th=np.array([0.0, 0.0, 0.1]),
                                 quality={"yaw": {"captures": caps, "captures_stale": "moved"}})
        with redirect_stdout(io.StringIO()):
            _recompute_yaw_with_wrist(cal)
        self.assertEqual(cal.yaw_rad, 0.5)


class OrcaWristFromGloveTest(unittest.TestCase):
    """sim_follow's glove hook: tracker POSE + glove frame → sink wrist; anything invalid → hold."""

    class Client:
        def __init__(self) -> None:
            self.pose = None
            self.calls = []

        def latest_valid(self, serial=None, require="position", **_):
            self.calls.append((serial, require))
            return self.pose

    class Sink:
        def __init__(self) -> None:
            self.wrist = []

        def set_orca_wrist(self, deg) -> None:
            self.wrist.append(deg)

    def test_forwards_estimates_and_holds_without_a_valid_tracker_pose(self) -> None:
        from tracker.calibration import matrix_to_quat
        from tracker.sim_follow import OrcaWristFromGlove

        cli, sink = self.Client(), self.Sink()
        hook = OrcaWristFromGlove(cli, "S", WristFlexEstimator(CAL, max_speed_deg=1e9), sink)
        r, s = sample(20.0)
        pos = np.zeros((21, 3))
        pos[9] = [math.sqrt(1 - s * s), s, 0.0]
        hook(pos)  # tracker not valid yet: nothing sent
        self.assertEqual(sink.wrist, [])
        cli.pose = type("P", (), {"orientation": matrix_to_quat(r)})()
        hook(pos)
        self.assertAlmostEqual(sink.wrist[-1], -20.0, places=4)
        cli.pose = None  # tracking lost / rotation only: the estimator holds the last command
        hook(pos)
        self.assertAlmostEqual(sink.wrist[-1], -20.0, places=4)
        self.assertTrue(hook.est.holding)
        self.assertTrue(all(req == "position" and ser == "S" for ser, req in cli.calls))


class WristOptionsTest(unittest.TestCase):
    def test_position_first_defaults_and_overrides(self) -> None:
        import argparse

        from tracker.sim_follow import wrist_options
        from tracker.wrist_flex import POSITION_FIRST_WRIST

        ns = lambda **kw: argparse.Namespace(**{"wrist_gain": None, "wrist_deadband": None, "wrist_max_flex": None, **kw})  # noqa: E731
        self.assertEqual(wrist_options(ns(), "position-first"), POSITION_FIRST_WRIST)
        self.assertEqual(wrist_options(ns(), "6dof"), {"gain": 1.0, "deadband_deg": 0.0, "max_flex_deg": 35.0})
        self.assertEqual(wrist_options(ns(wrist_gain=1.0, wrist_max_flex=50.0), "position-first"),
                         {"gain": 1.0, "deadband_deg": 10.0, "max_flex_deg": 35.0})


if __name__ == "__main__":
    unittest.main()
