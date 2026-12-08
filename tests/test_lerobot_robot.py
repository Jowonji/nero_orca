"""D1-L1-OFFLINE-01: LeRobot Robot adapter contract with fake devices behind the real safety path.

The devices are ``hardware.FakeNero`` / ``hardware.FakeOrca``; everything between the adapter and
them is the production ``NeroOutput`` / ``OrcaOutput`` code. No port, no SDK.
"""

from __future__ import annotations

import json
import time
import unittest
from pathlib import Path

import numpy as np
from orca_core import OrcaHandConfig

from hardware import NERO_MAX_JOINT_SPEED, FakeNero, FakeOrca, NeroOutput, OrcaOutput
from lerobot_integration.contract import CAMERAS, JOINT_NAMES, ORCA_JOINTS, dataset_features
from lerobot_integration.robot import (
    ExistingSafetyPathBackend,
    NeroOrcaRobot,
    NeroOrcaRobotConfig,
    ObservationInvalid,
)

ROOT = Path(__file__).resolve().parent.parent
HAND_CONFIG = ROOT / "config" / "orcahand_right" / "config.yaml"
OCTOBER_INFO = Path.home() / "workspace/nero_orca/datasets/nero-orca-pick-real-test/meta/info.json"
Q0 = np.array([0.0, 0.0, 0.0, 1.22, 0.0, 0.0, 1.31])


class FakeRgb:
    def __init__(self, shape, age_s=0.0):
        self.shape, self.age_s = shape, age_s

    def read(self):
        return np.full(self.shape, 7, dtype=np.uint8), time.monotonic() - self.age_s


class SpyNero(FakeNero):
    def __init__(self):
        super().__init__(Q0)
        self.calls: list[str] = []

    def connect(self):
        self.calls.append("connect")

    def enable(self, speed_percent):
        self.calls.append("enable")
        super().enable(speed_percent)


def make_robot(mode="shadow", dispatch="no_send", allow_real=False, hand=None, cam_age=0.0, **cfg):
    hand_cfg = OrcaHandConfig.from_config_path(config_path=str(HAND_CONFIG))
    nero_dev = SpyNero()
    orca_dev = FakeOrca(hand_cfg, hand if hand is not None else {j: 1.0 for j in ORCA_JOINTS})
    nero, orca = NeroOutput(mode, nero_dev, 20), OrcaOutput(mode, orca_dev)
    nero.connect()  # the operator's process owns connect/enable, not the adapter
    orca.connect()
    nero_dev.calls.clear()
    robot = NeroOrcaRobot(
        NeroOrcaRobotConfig(dispatch=dispatch, **cfg),
        backend=ExistingSafetyPathBackend(nero, orca, allow_real_dispatch=allow_real),
        cameras={c.key: FakeRgb(c.shape, cam_age) for c in CAMERAS},
    )
    robot.connect()
    return robot, nero_dev, orca_dev


def action_from(vec):
    return {n: float(v) for n, v in zip(JOINT_NAMES, vec)}


class ContractTest(unittest.TestCase):
    def test_schema_order_and_cameras(self):
        robot = NeroOrcaRobot(NeroOrcaRobotConfig())
        feats = robot.observation_features
        self.assertEqual(list(feats)[:24], list(JOINT_NAMES))
        self.assertEqual(feats["global_rgb"], (360, 640, 3))
        self.assertEqual(feats["local_rgb"], (480, 640, 3))
        self.assertEqual(list(robot.action_features), list(JOINT_NAMES))
        ds = dataset_features()
        self.assertEqual(
            sorted(ds), ["action", "observation.images.global_rgb", "observation.images.local_rgb", "observation.state"]
        )
        hand_cfg = OrcaHandConfig.from_config_path(config_path=str(HAND_CONFIG))
        self.assertEqual(tuple(hand_cfg.joint_ids), ORCA_JOINTS)

    def test_lerobot_record_features_equal_contract(self):
        from lerobot.datasets.utils import hw_to_dataset_features

        robot = NeroOrcaRobot(NeroOrcaRobotConfig())
        got = {
            **hw_to_dataset_features(robot.observation_features, "observation"),
            **hw_to_dataset_features(robot.action_features, "action"),
        }
        want = dataset_features()
        self.assertEqual(sorted(got), sorted(want))
        for key, feat in want.items():
            self.assertEqual(tuple(got[key]["shape"]), tuple(feat["shape"]), key)
            self.assertEqual(got[key]["dtype"], feat["dtype"], key)
        self.assertEqual(list(got["observation.state"]["names"]), list(JOINT_NAMES))

    @unittest.skipUnless(OCTOBER_INFO.exists(), "October dataset not on this machine")
    def test_order_matches_october_datasets(self):
        info = json.loads(OCTOBER_INFO.read_text())
        self.assertEqual(info["features"]["observation.state"]["names"], list(JOINT_NAMES))
        self.assertEqual(info["features"]["action"]["names"], list(JOINT_NAMES))


class ObservationTest(unittest.TestCase):
    def test_connect_opens_and_enables_nothing(self):
        robot, nero_dev, _ = make_robot(mode="real")
        self.assertEqual(nero_dev.calls, [])
        with self.assertRaises(RuntimeError):
            robot.calibrate()
        with self.assertRaises(RuntimeError):
            NeroOrcaRobot(NeroOrcaRobotConfig()).connect()  # no injected backend

    def test_valid_observation_is_feedback_in_deg(self):
        robot, _, _ = make_robot()
        obs = robot.get_observation()
        meta = robot.last_observation_meta
        self.assertTrue(meta.valid, meta.problems)
        np.testing.assert_allclose([obs[n] for n in JOINT_NAMES[:7]], np.degrees(Q0), atol=1e-9)
        self.assertEqual(obs["thumb_cmc"], 1.0)
        self.assertEqual(obs["global_rgb"].shape, (360, 640, 3))
        self.assertLessEqual(meta.t_request, meta.nero_stamp)
        self.assertLessEqual(meta.orca_read_end, meta.t_done)

    def test_missing_joint_or_stale_image_is_invalid(self):
        hand = {j: 1.0 for j in ORCA_JOINTS if j != "index_mcp"}
        robot, _, _ = make_robot(hand=hand)
        with self.assertRaises(ObservationInvalid) as ctx:
            robot.get_observation()
        self.assertIn("orca index_mcp: missing", ctx.exception.meta.problems)

        robot, _, _ = make_robot(hand=hand, allow_invalid_observation=True)
        obs = robot.get_observation()
        self.assertTrue(np.isnan(obs["index_mcp"]))
        self.assertFalse(robot.last_observation_meta.joint_valid[JOINT_NAMES.index("index_mcp")])

        robot, _, _ = make_robot(cam_age=1.0)
        with self.assertRaises(ObservationInvalid):
            robot.get_observation()

    def test_stale_nero_feedback_is_invalid(self):
        robot, _, _ = make_robot()
        robot.backend.nero.feedback_fresh = lambda: False
        with self.assertRaises(ObservationInvalid) as ctx:
            robot.get_observation()
        self.assertIn("nero: stale joint feedback", ctx.exception.meta.problems)

    def test_allowed_invalid_joints_are_nan_not_last_values(self):
        robot, _, orca_dev = make_robot(allow_invalid_observation=True)
        robot.backend.nero.feedback_fresh = lambda: False  # stale NERO feedback
        orca_dev.readback_issues = {"thumb_cmc": {"reason": "out of range"}}  # read by OrcaOutput
        obs = robot.get_observation()
        meta = robot.last_observation_meta
        self.assertFalse(meta.valid)
        self.assertTrue(all(np.isnan(obs[n]) for n in JOINT_NAMES[:7]))
        self.assertTrue(np.isnan(obs["thumb_cmc"]))
        self.assertIn("orca thumb_cmc: readback issue", meta.problems)
        self.assertEqual(obs["index_mcp"], 1.0)  # unflagged joints keep their reading
        for name in JOINT_NAMES:
            self.assertEqual(np.isnan(obs[name]), not meta.joint_valid[JOINT_NAMES.index(name)], name)


class DispatchTest(unittest.TestCase):
    def target(self):
        t = np.concatenate([np.degrees(Q0) + 30.0, np.full(17, 500.0)])  # big jump, beyond ROM
        return action_from(t)

    def test_no_send_never_reaches_devices(self):
        robot, nero_dev, orca_dev = make_robot(mode="real", dispatch="no_send", allow_real=True)
        robot.get_observation()
        out = robot.send_action(self.target())
        self.assertEqual((nero_dev.sent, orca_dev.sent), ([], []))
        self.assertTrue(all(np.isnan(v) for v in out.values()))
        rec = robot.last_dispatch
        self.assertEqual((rec.nero_status, rec.orca_status), ("not_sent", "not_sent"))
        self.assertEqual(rec.requested[0], self.target()["nero_joint1"])

    def test_shadow_delegate_sends_nothing(self):
        robot, nero_dev, orca_dev = make_robot(mode="shadow", dispatch="delegate", allow_real=True)
        robot.get_observation()
        robot.send_action(self.target())
        self.assertEqual((nero_dev.sent, orca_dev.sent), ([], []))
        self.assertEqual(robot.last_dispatch.nero_status, "not_sent")

    def test_real_delegate_refused_unless_backend_allows(self):
        robot, nero_dev, orca_dev = make_robot(mode="real", dispatch="delegate", allow_real=False)
        robot.get_observation()
        robot.send_action(self.target())
        self.assertEqual((nero_dev.sent, orca_dev.sent), ([], []))
        self.assertEqual(robot.last_dispatch.nero_status, "rejected")

    def test_delivered_is_the_safety_path_output(self):
        robot, nero_dev, orca_dev = make_robot(mode="real", dispatch="delegate", allow_real=True)
        robot.get_observation()
        req = self.target()
        out = robot.send_action(req)
        rec = robot.last_dispatch
        self.assertEqual((rec.nero_status, rec.orca_status), ("sent", "sent"))
        np.testing.assert_allclose([out[n] for n in JOINT_NAMES[:7]], np.degrees(nero_dev.sent[-1]))
        step = np.max(np.abs(np.radians([out[n] for n in JOINT_NAMES[:7]]) - Q0))
        self.assertLessEqual(step, NERO_MAX_JOINT_SPEED * 0.1 + 1e-9)  # rate-limited, not the 30 deg request
        roms = robot.backend.orca.config.joint_roms_dict
        for j in ORCA_JOINTS:
            self.assertEqual(out[j], float(roms[j][1]))  # clamped to ROM upper
            self.assertEqual(orca_dev.sent[-1][j], out[j])

    def test_bad_action_or_bad_observation_is_rejected(self):
        robot, nero_dev, orca_dev = make_robot(mode="real", dispatch="delegate", allow_real=True)
        robot.send_action(self.target())  # no observation yet
        self.assertIn("no valid observation before dispatch", robot.last_dispatch.reasons)
        robot.get_observation()
        bad = self.target()
        bad["wrist"] = float("nan")
        robot.send_action(bad)
        del bad["wrist"]
        robot.send_action(bad)
        self.assertEqual(robot.last_dispatch.nero_status, "rejected")
        self.assertEqual((nero_dev.sent, orca_dev.sent), ([], []))


if __name__ == "__main__":
    unittest.main()
