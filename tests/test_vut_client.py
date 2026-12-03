"""Unit tests for tracker.vut_client / tracker.stats (no tracker hardware needed).

    ../orca_teleop/.venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from tests.fake_vut_server import FakeVutServer, pose_payload, status_payload, unique_address
from tracker.stats import summarize
from tracker.vut_client import (
    DEVICE_INFO,
    GET_STATE_RESP,
    HEADER,
    HELLO,
    HELLO_ACK,
    POSE_EVENT,
    SERVER_STATS,
    STATUS_EVENT,
    DeviceState,
    MsgType,
    ProtocolError,
    TrackingStatus,
    VutClient,
    decode_device_list,
    decode_message,
    decode_pose,
    decode_status,
    encode_hello,
    encode_message,
    interpret_state,
    quat_angle_deg,
    quat_to_matrix,
)

ROOT = Path(__file__).resolve().parent.parent


def wait_until(pred, timeout: float = 2.0, step: float = 0.005) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(step)
    return bool(pred())


class LayoutTest(unittest.TestCase):
    """Struct sizes follow vut_types.h (#pragma pack(1))."""

    def test_sizes(self) -> None:
        self.assertEqual(HEADER.size, 12)
        self.assertEqual(HELLO.size, 40)
        self.assertEqual(HELLO_ACK.size, 16)
        self.assertEqual(DEVICE_INFO.size, 40)
        self.assertEqual(GET_STATE_RESP.size, 52)
        self.assertEqual(POSE_EVENT.size, 100)
        self.assertEqual(STATUS_EVENT.size, 24)
        self.assertEqual(SERVER_STATS.size, 48)

    def test_hello_matches_official_client(self) -> None:
        # Bytes the HTC vut_demo sent to a fake server (captured 2026-12-03), name swapped.
        captured = bytes.fromhex(
            "010100000000000028000000"  # header: HELLO, v1, flags 0, rid 0, len 40
            "01000000030000007675745f64656d6f" + "00" * 24
        )
        self.assertEqual(encode_hello("vut_demo"), captured)

    def test_long_client_name_keeps_terminator(self) -> None:
        msg = encode_hello("x" * 100)
        name = msg[HEADER.size + 8 :]
        self.assertEqual(len(name), 32)
        self.assertEqual(name[-1], 0)


class DecodeTest(unittest.TestCase):
    def test_pose_roundtrip(self) -> None:
        q = np.array([0.1, -0.2, 0.3, 0.9])
        q /= np.linalg.norm(q)
        payload = pose_payload(device_id=4, position=(1.0, -2.0, 0.5), quat=tuple(q), timestamp_ns=123, flags=7)
        pose = decode_pose(payload, recv_ns=200, state=2)
        self.assertEqual((pose.device_id, pose.timestamp_ns, pose.flags, pose.serial), (4, 123, 7, "FAKE0001"))
        np.testing.assert_allclose(pose.position, [1.0, -2.0, 0.5], atol=1e-6)
        np.testing.assert_allclose(pose.orientation, q, atol=1e-6)
        self.assertAlmostEqual(pose.latency_s, 77e-9)
        self.assertEqual(pose.state, 2)

    def test_message_framing(self) -> None:
        msg = encode_message(MsgType.EVT_STATUS, status_payload(state=4, timestamp_ns=9), request_id=0)
        t, rid, payload = decode_message(msg)
        self.assertEqual((t, rid), (MsgType.EVT_STATUS, 0))
        st = decode_status(payload, recv_ns=10)
        self.assertEqual((st.device_id, st.state, st.timestamp_ns), (3, 4, 9))

    def test_malformed_packets(self) -> None:
        good = encode_message(MsgType.EVT_POSE, pose_payload())
        with self.assertRaises(ProtocolError):
            decode_message(good[:8])  # shorter than the header
        with self.assertRaises(ProtocolError):
            decode_message(good[:-1])  # payload_len mismatch
        with self.assertRaises(ProtocolError):
            decode_message(good[:1] + b"\x02" + good[2:])  # protocol version 2
        with self.assertRaises(ProtocolError):
            decode_pose(pose_payload()[:-4], 0)  # truncated payload
        with self.assertRaises(ProtocolError):
            decode_pose(pose_payload(position=(math.nan, 0.0, 0.0)), 0)
        with self.assertRaises(ProtocolError):
            decode_pose(pose_payload(quat=(0.0, 0.0, 0.0, 0.0)), 0)
        with self.assertRaises(ProtocolError):
            decode_pose(pose_payload(quat=(0.0, 0.0, 0.0, 2.0)), 0)
        with self.assertRaises(ProtocolError):
            decode_pose(pose_payload(device_id=0), 0)
        with self.assertRaises(ProtocolError):
            decode_device_list(struct.pack("<I", 2) + DEVICE_INFO.pack(1, 2, b"a"))

    def test_quaternion_renormalised_within_tolerance(self) -> None:
        pose = decode_pose(pose_payload(quat=(0.0, 0.0, 0.0, 1.02)), 0)
        self.assertAlmostEqual(float(np.linalg.norm(pose.orientation)), 1.0, places=9)

    def test_quat_helpers(self) -> None:
        h = math.sqrt(0.5)
        r = quat_to_matrix(np.array([0.0, 0.0, h, h]))  # +90 deg about z
        np.testing.assert_allclose(r @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(quat_angle_deg([0, 0, 0, 1], [0, 0, h, h]), 90.0, places=6)
        self.assertAlmostEqual(quat_angle_deg([0, 0, 0, 1], [0, 0, 0, -1]), 0.0, places=6)


class ClientTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeVutServer()
        self.client = VutClient(self.server.address, client_name="test", backoff_s=(0.05, 0.2), poll_s=0.05)
        self.addCleanup(self.server.close)
        self.addCleanup(self.client.stop)

    def connect(self) -> None:
        self.client.start()
        self.assertTrue(self.client.wait_connected(2.0), self.client.last_error)
        self.assertTrue(self.server.wait_client())
        # The client seeds states with LIST_DEVICES right after the handshake.
        self.assertTrue(wait_until(lambda: self.client.state(3) == DeviceState.READY))

    def test_handshake_and_queries(self) -> None:
        self.connect()
        t, rid, payload = self.server.received[0]
        self.assertEqual((t, rid), (MsgType.HELLO, 0))
        version, _, mask, name = HELLO.unpack(payload)
        self.assertEqual((version, mask, name.rstrip(b"\0")), (1, 3, b"test"))
        self.assertEqual(self.client.session_id, 42)
        devs = self.client.list_devices()
        self.assertEqual([(d.device_id, d.state, d.name) for d in devs], [(3, 2, "FAKE0001")])
        info, _ts = self.client.get_device_state(3)
        self.assertEqual(info.name, "FAKE0001")
        self.assertIsNone(self.client.get_device_state(9))
        self.assertEqual(self.client.get_server_stats().device_count, 1)

    def test_pose_valid_only_while_ready_and_fresh(self) -> None:
        self.connect()
        self.server.send_pose(position=(0.5, 1.0, -0.25))
        self.assertTrue(wait_until(lambda: self.client.latest() is not None))
        pose = self.client.latest_valid(max_age_s=1.0)
        self.assertIsNotNone(pose)
        np.testing.assert_allclose(pose.position, [0.5, 1.0, -0.25], atol=1e-6)
        self.assertEqual(pose.state, DeviceState.READY)

        self.server.send_status(state=DeviceState.ROTATION_ONLY)
        self.assertTrue(wait_until(lambda: self.client.state(3) == DeviceState.ROTATION_ONLY))
        self.server.send_pose()
        time.sleep(0.05)
        self.assertIsNone(self.client.latest_valid(max_age_s=1.0))
        self.assertIsNotNone(self.client.latest_valid(max_age_s=1.0, require="rotation"))

        self.server.send_status(state=DeviceState.LOST_TRACKING)
        self.assertTrue(wait_until(lambda: self.client.state(3) == DeviceState.LOST_TRACKING))
        self.assertIsNone(self.client.latest_valid(max_age_s=1.0, require="rotation"))

        self.server.send_status(state=DeviceState.READY)
        self.server.send_pose()
        self.assertTrue(wait_until(lambda: self.client.latest_valid(max_age_s=1.0) is not None))
        olds = [(o, n) for _, _, o, n in self.client.transitions()]
        self.assertEqual(olds, [(None, 2), (2, 4), (4, 3), (3, 2)])

    def test_undocumented_state_is_invalid(self) -> None:
        # The live daemon reported state 20 (not in vut::DeviceState) on 2026-12-03.
        self.connect()
        self.server.send_status(state=20)
        self.assertTrue(wait_until(lambda: self.client.state(3) == 20))
        self.server.send_pose()
        self.assertTrue(wait_until(lambda: self.client.latest() is not None))
        self.assertIsNone(self.client.latest_valid(max_age_s=1.0))
        self.assertIsNone(self.client.latest_valid(max_age_s=1.0, require="rotation"))

    def test_state18_invalid_by_default_raw_kept(self) -> None:
        self.connect()
        self.server.send_status(state=18)
        self.assertTrue(wait_until(lambda: self.client.state(3) == 18))
        self.server.send_pose()
        self.assertTrue(wait_until(lambda: self.client.latest() is not None))
        pose = self.client.latest()
        self.assertEqual((pose.state, pose.tracking), (18, TrackingStatus.INVALID))
        self.assertEqual(self.client.tracking(3), TrackingStatus.INVALID)
        self.assertIsNone(self.client.latest_valid(max_age_s=1.0))

    def test_valid_epoch_counts_every_return_to_pose(self) -> None:
        self.connect()
        self.assertEqual(self.client.valid_epoch(3), 1)  # first READY after connect
        for state, epoch in ((4, 1), (2, 2), (3, 2), (20, 2), (2, 3), (18, 3), (2, 4)):
            self.server.send_status(state=state)
            self.assertTrue(wait_until(lambda s=state: self.client.state(3) == s))
            self.assertEqual(self.client.valid_epoch(3), epoch, f"after state {state}")
        self.server.send_pose()
        self.assertTrue(wait_until(lambda: self.client.latest_valid(max_age_s=1.0) is not None))
        self.assertEqual(self.client.latest_valid(max_age_s=1.0).valid_epoch, 4)
        self.assertEqual(self.client.latest().valid_epoch, 4)

    def test_stale_pose_rejected(self) -> None:
        self.connect()
        self.server.send_pose()
        self.assertTrue(wait_until(lambda: self.client.latest_valid(max_age_s=0.5) is not None))
        time.sleep(0.15)
        self.assertIsNone(self.client.latest_valid(max_age_s=0.1))
        self.assertIsNotNone(self.client.latest())  # still inspectable

    def test_bad_packets_counted_and_connection_kept(self) -> None:
        self.connect()
        self.server.send_raw(b"\x30\x01")  # shorter than the header
        self.server.send_raw(encode_message(MsgType.EVT_POSE, pose_payload()[:50]))
        self.server.send_raw(encode_message(MsgType.EVT_POSE, pose_payload(quat=(0, 0, 0, 0))))
        self.server.send_raw(encode_message(0x7F, b"\x00\x01"))  # unknown type
        self.server.send_pose(position=(0.0, 0.0, 1.0))
        self.assertTrue(wait_until(lambda: self.client.latest() is not None))
        c = self.client.counters()
        self.assertEqual(c["bad_packets"], 3)
        self.assertEqual(c["unknown_messages"], 1)
        self.assertEqual(c["poses"], 1)
        self.assertTrue(self.client.connected)

    def test_reconnect_resets_trust(self) -> None:
        events: list[bool] = []
        self.client.add_listener(on_connection=events.append)
        self.connect()
        self.server.send_pose()
        self.assertTrue(wait_until(lambda: self.client.latest_valid(max_age_s=1.0) is not None))

        self.server.devices = [(3, DeviceState.PREPARING, b"FAKE0001")]
        self.server.drop_client()
        self.assertTrue(wait_until(lambda: not self.client.connected))
        self.assertIsNone(self.client.latest_valid(max_age_s=1.0))
        self.assertTrue(wait_until(lambda: self.client.connected, timeout=3.0), self.client.last_error)
        self.assertTrue(self.server.wait_client())
        self.assertTrue(wait_until(lambda: self.client.state(3) == DeviceState.PREPARING))
        self.server.send_pose()
        time.sleep(0.05)
        self.assertIsNone(self.client.latest_valid(max_age_s=1.0))  # not READY after reconnect

        self.server.send_status(state=DeviceState.READY)
        self.server.send_pose()
        self.assertTrue(wait_until(lambda: self.client.latest_valid(max_age_s=1.0) is not None))
        c = self.client.counters()
        self.assertEqual((c["connections"], c["disconnects"]), (2, 1))
        self.assertEqual(events, [True, False, True])
        self.assertEqual(self.client.valid_epoch(3), 2)  # READY after reconnect is a new epoch

    def test_waits_for_server_to_appear(self) -> None:
        address = unique_address("late")
        client = VutClient(address, backoff_s=(0.05, 0.1), poll_s=0.05)
        self.addCleanup(client.stop)
        client.start()
        self.assertFalse(client.wait_connected(0.2))
        self.assertGreater(client.counters()["connect_failures"], 0)
        late = FakeVutServer(address)
        self.addCleanup(late.close)
        self.assertTrue(client.wait_connected(2.0), client.last_error)

    def test_hello_timeout(self) -> None:
        silent = FakeVutServer(ack_hello=False)
        self.addCleanup(silent.close)
        client = VutClient(silent.address, connect_timeout_s=0.1, backoff_s=(0.05, 0.1), poll_s=0.05)
        self.addCleanup(client.stop)
        client.start()
        self.assertFalse(client.wait_connected(0.5))
        self.assertIn("HELLO_ACK", client.last_error)
        self.assertGreaterEqual(client.counters()["connect_failures"], 2)

    def test_request_timeout_when_disconnected(self) -> None:
        with self.assertRaises(ConnectionError):
            self.client.list_devices(timeout_s=0.1)

    def test_device_selection(self) -> None:
        self.server.devices = [(1, 2, b"AAA"), (2, 2, b"BBB")]
        self.client.start()
        self.assertTrue(self.client.wait_connected(2.0))
        self.assertTrue(self.server.wait_client())
        self.assertTrue(wait_until(lambda: len(self.client.states()) == 2))
        self.server.send_pose(device_id=1, serial=b"AAA", position=(1.0, 0.0, 0.0))
        self.server.send_pose(device_id=2, serial=b"BBB", position=(2.0, 0.0, 0.0))
        self.assertTrue(wait_until(lambda: self.client.latest(device_id=2) is not None))
        self.assertIsNone(self.client.latest())  # ambiguous: two trackers, none chosen
        self.assertEqual(self.client.latest(serial="BBB").position[0], 2.0)
        self.assertEqual(self.client.latest_valid(serial="AAA", max_age_s=1.0).position[0], 1.0)
        self.assertIsNone(self.client.latest(serial="ZZZ"))


class InterpretStateTest(unittest.TestCase):
    def test_table(self) -> None:
        self.assertEqual(interpret_state(2), TrackingStatus.POSE)
        self.assertEqual(interpret_state(4), TrackingStatus.ROTATION_ONLY)
        self.assertEqual(interpret_state(18), TrackingStatus.INVALID)
        self.assertEqual(interpret_state(18, accept_state18=True), TrackingStatus.POSE)
        for raw in (20, None, 0, 1, 3, 5, 6, 7, 8, 9, 16, 17, 19, 34, 0x12 | 0x20, 255, -1):
            for opt in (False, True):
                self.assertEqual(interpret_state(raw, opt), TrackingStatus.INVALID, (raw, opt))

    def test_no_bit_masking(self) -> None:
        # Values sharing the low bits of READY/ROTATION_ONLY are not promoted.
        for raw in (0x22, 0x42, 0x82, 0x24, 0x0A, 0x0C):
            self.assertEqual(interpret_state(raw, accept_state18=True), TrackingStatus.INVALID)


class Accept18ClientTest(unittest.TestCase):
    def test_option_only_promotes_18(self) -> None:
        server = FakeVutServer()
        self.addCleanup(server.close)
        server.devices = [(3, 18, b"FAKE0001")]
        client = VutClient(server.address, poll_s=0.05, accept_state18=True)
        self.addCleanup(client.stop)
        client.start()
        self.assertTrue(client.wait_connected(2.0))
        self.assertTrue(server.wait_client())
        self.assertTrue(wait_until(lambda: client.state(3) == 18))
        server.send_pose()
        self.assertTrue(wait_until(lambda: client.latest_valid(max_age_s=1.0) is not None))
        pose = client.latest_valid(max_age_s=1.0)
        self.assertEqual((pose.state, pose.tracking, pose.valid_epoch), (18, TrackingStatus.POSE, 1))
        server.send_status(state=20)
        self.assertTrue(wait_until(lambda: client.state(3) == 20))
        self.assertIsNone(client.latest_valid(max_age_s=1.0))
        self.assertIsNone(client.latest_valid(max_age_s=1.0, require="rotation"))


class RecorderTest(unittest.TestCase):
    def test_raw_and_interpreted_recorded_separately(self) -> None:
        from tracker.listen import Recorder

        rec = Recorder()
        for raw, epoch in ((2, 1), (18, 1), (None, 0)):
            pose = decode_pose(pose_payload(), recv_ns=1, state=raw)
            rec.on_pose(
                __import__("dataclasses").replace(pose, tracking=interpret_state(raw), valid_epoch=epoch)
            )
        a = rec.arrays()
        self.assertEqual(a["state"].tolist(), [2, 18, -1])
        self.assertEqual(a["tracking"].tolist(), [int(TrackingStatus.POSE), 0, 0])
        self.assertEqual(a["valid_epoch"].tolist(), [1, 1, 0])


class StatsTest(unittest.TestCase):
    def test_rate_latency_jitter(self) -> None:
        rng = np.random.default_rng(0)
        n = 1200
        ts = (np.arange(n) * 1e9 / 120).astype(np.int64)
        ts[600:] += 100_000_000  # one 108 ms dropout
        rx = ts + 2_000_000  # 2 ms latency
        pos = np.array([0.1, 1.0, -0.5]) + rng.normal(0.0, 0.001, (n, 3))
        quat = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
        quat[::2] *= -1.0  # sign flips must not count as rotation
        s = summarize(ts, rx, pos, quat)
        self.assertAlmostEqual(s["latency_p50_ms"], 2.0, places=6)
        self.assertEqual(s["gaps_over_ms"], 1.0)
        self.assertGreater(s["gap_max_ms"], 100.0)
        self.assertAlmostEqual(s["gap_p95_ms"], 1000 / 120, places=3)
        for axis in "xyz":
            self.assertAlmostEqual(s[f"pos_std_{axis}_mm"], 1.0, delta=0.1)
        self.assertLess(s["rot_rms_deg"], 1e-5)
        self.assertEqual(s["non_monotonic"], 0.0)

    def test_short_input(self) -> None:
        self.assertEqual(summarize(np.array([1]), np.array([2])), {"count": 1.0})


VUT_DUMP = Path(os.environ.get("VUT_DUMP", Path.home() / ".cache" / "nero_orca" / "vut_dump"))


@unittest.skipUnless(VUT_DUMP.exists(), f"official-SDK logger not built ({VUT_DUMP}); make -C tracker/tools")
class OfficialSdkAgreementTest(unittest.TestCase):
    """HTC's SDK decodes the fake server's packets to the same values as our decoder."""

    def test_sdk_reads_same_pose(self) -> None:
        tmp = Path(tempfile.mkdtemp(dir="/tmp", prefix="vut"))
        self.addCleanup(shutil.rmtree, tmp, True)
        sock_path = str(tmp / "s")  # short: AF_UNIX paths are limited to 107 bytes
        server = FakeVutServer(sock_path)
        self.addCleanup(server.close)
        out = tmp / "dump.csv"
        proc = subprocess.Popen([str(VUT_DUMP), str(out), "1.0", sock_path],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertTrue(server.wait_client(3.0))
        q = np.array([0.2, -0.1, 0.4, 0.88])
        q /= np.linalg.norm(q)
        payload = pose_payload(device_id=2, position=(0.123, -4.5, 6.25), quat=tuple(q), timestamp_ns=987654321)
        server.send_raw(encode_message(MsgType.EVT_POSE, payload))
        server.send_raw(encode_message(MsgType.EVT_STATUS, status_payload(device_id=2, state=4, error=5)))
        proc.wait(timeout=5)
        rows = out.read_text().splitlines()[1:]
        pose_row = next(r for r in rows if r.startswith("pose,")).split(",")
        status_row = next(r for r in rows if r.startswith("status,")).split(",")
        ours = decode_pose(payload, 0)
        self.assertEqual(int(pose_row[1]), ours.device_id)
        self.assertEqual(int(pose_row[2]), ours.timestamp_ns)
        np.testing.assert_allclose([float(v) for v in pose_row[4:7]], ours.position, atol=1e-7)
        np.testing.assert_allclose([float(v) for v in pose_row[7:11]], ours.orientation, atol=1e-6)
        self.assertEqual(pose_row[12], ours.serial)
        self.assertEqual((int(status_row[1]), int(status_row[11]), int(status_row[12])), (2, 4, 5))


if __name__ == "__main__":
    unittest.main()
