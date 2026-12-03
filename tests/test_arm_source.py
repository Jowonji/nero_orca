"""TrackerArmSource: what reaches the arm for each tracker state, and the state-18 output policy."""

from __future__ import annotations

import time
import unittest

import numpy as np

from arm_ik import WristPositionMirror
from tests.fake_vut_server import FakeVutServer
from tracker.arm_source import TrackerArmSource, check_state18_policy
from tracker.calibration import R_UP, TrackerCalibration
from tracker.vut_client import TrackerPose, TrackingStatus, VutClient


class RecordingSink:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def update_robot_pose(self, xyz, rot, epoch) -> None:
        self.calls.append(("pose", np.array(xyz), None if rot is None else np.array(rot), epoch))

    def invalidate_arm_input(self) -> None:
        self.calls.append(("invalid",))


class ScriptedClient:
    def __init__(self) -> None:
        self.next: TrackerPose | None = None
        self.requests: list[dict] = []

    def latest_valid(self, **kw):
        self.requests.append(kw)
        return self.next


def pose(epoch=1, position=(0.1, 1.0, 0.2), serial="TRK1") -> TrackerPose:
    return TrackerPose(device_id=3, serial=serial, timestamp_ns=0, recv_ns=0, position=np.array(position),
                       orientation=np.array([0.0, 0.0, 0.0, 1.0]), velocity=np.zeros(3),
                       angular_velocity=np.zeros(3), flags=0, state=2, tracking=TrackingStatus.POSE,
                       valid_epoch=epoch)


class SourceUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = ScriptedClient()
        self.sink = RecordingSink()
        self.calib = TrackerCalibration(serial="TRK1", yaw_rad=0.0, t_th=np.array([0.0, -0.05, 0.0]))
        self.src = TrackerArmSource(self.client, self.calib, self.sink)

    def test_forwards_calibrated_pose_with_epoch(self) -> None:
        self.client.next = pose(epoch=4)
        self.assertTrue(self.src.step())
        kind, xyz, rot, epoch = self.sink.calls[-1]
        self.assertEqual((kind, epoch), ("pose", 4))
        np.testing.assert_allclose(xyz, R_UP @ np.array([0.1, 0.95, 0.2]))
        np.testing.assert_allclose(rot, R_UP)
        req = self.client.requests[-1]
        self.assertEqual((req["serial"], req["require"]), ("TRK1", "position"))

    def test_invalid_holds_and_counts(self) -> None:
        self.client.next = pose()
        self.src.step()
        self.client.next = None
        self.assertFalse(self.src.step())
        self.assertFalse(self.src.step())
        self.assertEqual(self.sink.calls[-1], ("invalid",))
        self.assertEqual(self.src.counts["invalidations"], 1)  # one valid→invalid edge
        self.client.next = pose(epoch=2)
        self.src.step()
        self.assertEqual(self.src.counts["epoch_changes"], 1)

    def test_other_tracker_is_rejected(self) -> None:
        self.client.next = pose(serial="OTHER")
        self.assertFalse(self.src.step())
        self.assertEqual(self.sink.calls[-1], ("invalid",))

    def test_position_only_mode_sends_no_rotation(self) -> None:
        src = TrackerArmSource(self.client, self.calib, self.sink, use_orientation=False)
        self.client.next = pose()
        src.step()
        self.assertIsNone(self.sink.calls[-1][2])

    def test_state18_policy(self) -> None:
        check_state18_policy(False, "real", "real")
        check_state18_policy(True, "sim", "sim")
        for outputs in (("shadow", "sim"), ("sim", "real"), ("real",)):
            with self.assertRaises(ValueError):
                check_state18_policy(True, *outputs)


class SourceWithClientTest(unittest.TestCase):
    """Real VutClient + fake tracker_server + real WristPositionMirror."""

    def setUp(self) -> None:
        self.server = FakeVutServer()
        self.server.devices = [(3, 2, b"FAKE0001")]
        self.client = VutClient(self.server.address, client_name="t", backoff_s=(0.05, 0.2), poll_s=0.05).start()
        self.addCleanup(self.server.close)
        self.addCleanup(self.client.stop)
        self.assertTrue(self.client.wait_connected(2.0))
        self.mirror = WristPositionMirror()
        calib = TrackerCalibration(serial="FAKE0001")
        self.src = TrackerArmSource(self.client, calib, _MirrorSink(self.mirror))

    def settle(self, state: int, n: int = 3) -> None:
        self.server.send_status(state=state)
        for _ in range(n):
            self.server.send_pose()
        time.sleep(0.05)  # status + poses processed
        self.server.send_pose()  # and one fresh pose (max_age 0.1 s) right before the check
        time.sleep(0.02)

    def test_states_gate_the_arm(self) -> None:
        self.settle(2)
        self.assertTrue(self.src.step())
        wrist = self.mirror.snapshot()
        self.assertEqual((wrist.frame, wrist.epoch[0]), ("robot", self.client.valid_epoch(3)))
        first_epoch = wrist.epoch
        for raw in (4, 3, 18, 19, 20, 8, 99):  # rotation only, lost, unconfirmed flags, off, unknown
            self.settle(raw)
            self.assertFalse(self.src.step(), f"state {raw}")
            self.assertIsNone(self.mirror.snapshot(), f"state {raw}")
        self.settle(2)
        self.assertTrue(self.src.step())
        self.assertNotEqual(self.mirror.snapshot().epoch, first_epoch)  # re-anchor forced

    def test_stale_stream_invalidates(self) -> None:
        self.settle(2)
        self.assertTrue(self.src.step())
        time.sleep(0.15)  # > DEFAULT_MAX_AGE_S with no new pose
        self.assertFalse(self.src.step())
        self.assertIsNone(self.mirror.snapshot())


class _MirrorSink:
    def __init__(self, mirror: WristPositionMirror) -> None:
        self._m = mirror

    def update_robot_pose(self, xyz, rot, epoch) -> None:
        self._m.update_robot_pose(xyz, rot, epoch)

    def invalidate_arm_input(self) -> None:
        self._m.invalidate()


if __name__ == "__main__":
    unittest.main()
