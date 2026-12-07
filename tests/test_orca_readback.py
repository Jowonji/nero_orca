"""H1-ORCA-READBACK-02: an Orca reading that is not a valid real pose is never published as one.

The read-only orca_core hand (real SDK client and packet handler) on a fake Feetech port with
per-motor register values. Cases: normal range, a wrap the SDK corrects, the H1-READONLY-01 anomaly
(motors 4/5/6/13: the SDK's ±2π wrap does not restore the calibrated range and the joint angle comes
out finite but wrong, ~132 deg), communication failure, and resource cleanup. The entry points
(``mirror_real``, ``real_follow``) stop or refuse without a non-read packet or a CAN frame."""

from __future__ import annotations

import gc
import io
import math
import unittest
from unittest import mock

import numpy as np

import combined_sink
import hardware
import mirror_real
from hardware import ReadOnlyOrcaHand
from tests.h0_fakes import (ServoSerial, VirtualReadOnlyNero, cleanup_hand_config, hand_config_path, register,
                            servo_port)
from tests import test_h0_integration as h0_int  # module ref: its TestCases are not re-collected here
from tests.test_h0_integration import EntryRig, SpyNero
from tracker import real_follow as rf

# H1-READONLY-01 first reading (rad) of the four abduction motors, from the log.
ANOMALY = {4: 5.513, 5: 5.551, 6: 5.536, 13: 0.756}
ANOMALY_JOINTS = {4: "index_abd", 5: "middle_abd", 6: "ring_abd", 13: "pinky_abd"}
SDK_JOINT_DEG = {"index_abd": 132.03, "middle_abd": 131.06, "ring_abd": 133.29, "pinky_abd": 133.75}


def tearDownModule() -> None:
    cleanup_hand_config()


def anomaly_serial(**kw) -> ServoSerial:
    return ServoSerial(raws={m: register(v) for m, v in ANOMALY.items()}, **kw)


class OrcaReadbackDriverTest(unittest.TestCase):
    def make(self, ser: ServoSerial) -> ReadOnlyOrcaHand:
        with mock.patch.object(ReadOnlyOrcaHand, "_open_port", servo_port(ser)):
            dev = ReadOnlyOrcaHand(hand_config_path())
            dev.connect()
        self.addCleanup(dev.close)
        return dev

    def sdk_joint_deg(self, dev: ReadOnlyOrcaHand) -> dict:
        """What the unmodified SDK path (``OrcaHand.get_joint_position``) returns for the same port."""
        dev._hand._motor_client = dev._client
        try:
            return dict(dev._hand.get_joint_position().as_dict())
        finally:
            dev._hand._motor_client = None

    def assert_reads_only(self, ser: ServoSerial) -> None:
        self.assertTrue(ser.written)
        self.assertEqual(ser.instructions() - hardware.FEETECH_READ_INSTRUCTIONS, set())

    def test_normal_range_is_valid_and_unchanged(self) -> None:
        ser = ServoSerial()
        dev = self.make(ser)
        deg = dev.read_deg()
        self.assertEqual(dev.readback_issues, {})
        self.assertTrue(all(math.isfinite(v) for v in deg.values()))
        self.assertEqual(deg, self.sdk_joint_deg(dev))  # in-range conversion is the SDK's, bit for bit
        self.assertEqual(dev._hand._wrap_offsets_dict, {m: 0.0 for m in dev.config.motor_ids})
        self.assert_reads_only(ser)

    def test_wrap_the_sdk_corrects_is_valid(self) -> None:
        # pinky_abd (motor 13, limits 4.628..5.512 rad) read as -0.9 rad: SDK wrap -2pi -> 5.383 rad, in range
        ser = ServoSerial(raws={13: register(-0.9)})
        dev = self.make(ser)
        deg = dev.read_deg()
        self.assertEqual(dev.readback_issues, {})
        self.assertAlmostEqual(dev._hand._wrap_offsets_dict[13], -2 * np.pi)
        lo = dev._hand.motor_limits_dict[13][0]
        ratio = dev._hand.calibration.joint_to_motor_ratios_dict[13]
        raw = (register(-0.9) & 0x7FFF) * -2 * np.pi / 4096
        self.assertAlmostEqual(deg["pinky_abd"], -30 + (raw + 2 * np.pi - lo) / ratio, places=4)
        self.assertTrue(-30 <= deg["pinky_abd"] <= 30)

    def test_anomaly_reproduced_and_marked_invalid(self) -> None:
        ser = anomaly_serial()
        dev = self.make(ser)
        sdk = self.sdk_joint_deg(dev)
        for joint, value in SDK_JOINT_DEG.items():  # the SDK alone: finite, wrong, ~132 deg
            self.assertAlmostEqual(sdk[joint], value, delta=0.2, msg=joint)
        deg = dev.read_deg()
        self.assertEqual(set(dev.readback_issues), set(ANOMALY_JOINTS.values()))
        for motor_id, joint in ANOMALY_JOINTS.items():
            info = dev.readback_issues[joint]
            self.assertTrue(math.isnan(deg[joint]), joint)
            self.assertEqual((info["motor_id"], info["kind"]), (motor_id, "range"))
            self.assertIn("outside calibrated range after SDK wrap", info["reason"])
            lo, hi = info["motor_limits_rad"]
            self.assertFalse(lo <= info["corrected_rad"] <= hi)
            self.assertAlmostEqual(abs(info["wrap_rad"]), 2 * np.pi)
            self.assertAlmostEqual(info["raw_rad"], ANOMALY[motor_id], delta=1e-3)
        self.assertTrue(all(math.isfinite(v) for j, v in deg.items() if j not in SDK_JOINT_DEG))
        self.assert_reads_only(ser)

    def test_past_wrist_wrap_failure_marked_invalid(self) -> None:
        # datasets/nero-orca-pick-real-test.log (2026-10-23): motor 1 read 0.856 rad, the SDK chose -2pi
        # (corrected 7.139 rad, limits 3.779..5.498) and logged offsets as if the wrap had worked.
        ser = ServoSerial(raws={1: register(0.855961263179779)})
        dev = self.make(ser)
        deg = dev.read_deg()
        self.assertEqual(set(dev.readback_issues), {"wrist"})
        info = dev.readback_issues["wrist"]
        self.assertAlmostEqual(info["wrap_rad"], -2 * np.pi)
        self.assertGreater(info["corrected_rad"], info["motor_limits_rad"][1])
        self.assertEqual(info["kind"], "range")
        self.assertTrue(math.isnan(deg["wrist"]))
        self.assert_reads_only(ser)

    def test_failed_reads_are_invalid_not_zero(self) -> None:
        ser = ServoSerial(silent={5})  # motor 5 = middle_abd does not answer
        dev = self.make(ser)
        deg = dev.read_deg()
        self.assertTrue(math.isnan(deg["middle_abd"]))
        self.assertEqual(set(dev.readback_issues), {"middle_abd"})
        self.assertEqual(dev.readback_issues["middle_abd"]["kind"], "comm")
        ser.silent_all = True
        deg = dev.read_deg()
        self.assertTrue(all(math.isnan(v) for v in deg.values()))
        self.assertEqual({i["kind"] for i in dev.readback_issues.values()}, {"comm"})
        self.assert_reads_only(ser)

    def test_issue_cleared_when_reading_recovers(self) -> None:
        ser = ServoSerial(silent={5})
        dev = self.make(ser)
        dev.read_deg()
        ser.silent.clear()
        with self.assertLogs(hardware.logger, "INFO") as logs:
            deg = dev.read_deg()
        self.assertEqual(dev.readback_issues, {})
        self.assertTrue(math.isfinite(deg["middle_abd"]))
        self.assertTrue(any("valid on all" in line for line in logs.output))

    def test_close_after_invalid_reading_writes_nothing(self) -> None:
        ser = anomaly_serial()
        dev = self.make(ser)
        dev.read_deg()
        dev.close()
        n = len(ser.written)
        dev._hand.disconnect()  # what OrcaHand.__del__ does
        del dev
        gc.collect()
        self.assertEqual(len(ser.written), n)
        self.assertFalse(ser.is_open)
        self.assertEqual(ser.instructions() - hardware.FEETECH_READ_INSTRUCTIONS, set())

    def test_issue_function_never_clamps_or_flips(self) -> None:
        ser = anomaly_serial()
        dev = self.make(ser)
        dev.read_deg()
        self.assertEqual(dev._hand.motor_limits_dict[4][0], 0.7792622447013855)  # calibration untouched
        info = dev.readback_issues["index_abd"]
        self.assertAlmostEqual(info["joint_deg"], SDK_JOINT_DEG["index_abd"], delta=0.2)  # reported as read
        self.assertIn("INVALID", hardware.format_orca_issue(info))


class StubSink:
    def __init__(self, issues: dict, error: str | None = None) -> None:
        self.orca_readback_issues = issues
        self.hand_feedback_error = error


def issue(kind: str) -> dict:
    return {"joint": "middle_abd", "motor_id": 5, "raw_rad": float("nan"), "raw_ticks": None, "wrap_rad": 0.0,
            "corrected_rad": float("nan"), "motor_limits_rad": (0.767, 1.545), "joint_deg": float("nan"),
            "joint_rom_deg": [-27, 27], "kind": kind, "reason": "x"}


class MirrorPolicyTest(unittest.TestCase):
    def test_check_orca_policy(self) -> None:
        mirror_real._check_orca(StubSink({}), first=True)
        mirror_real._check_orca(StubSink({}), first=False)
        with self.assertRaises(mirror_real.OrcaReadbackInvalid):  # strict sink stopped on its own read
            mirror_real._check_orca(StubSink({}, "missing/NaN joints ['wrist']"), first=False)
        # READBACK-03: a transient read failure while mirroring also stops (no held pose shown as real)
        for first, kind in ((True, "comm"), (True, "range"), (False, "range"), (False, "comm")):
            with self.subTest(first=first, kind=kind):
                with self.assertRaises(mirror_real.OrcaReadbackInvalid) as cm:
                    mirror_real._check_orca(StubSink({"middle_abd": issue(kind)}), first=first)
                self.assertIn("motor 5 / middle_abd", str(cm.exception.code))
                self.assertIn("nothing was written", str(cm.exception.code))


class EntryPointReadbackTest(EntryRig):
    def mirror_patches(self, ser: ServoSerial):
        return h0_int.MirrorRealTest.patches(self, ser)  # headless sink, virtual CAN, fake servo port

    def test_mirror_stops_on_anomaly_reads_only_and_closes(self) -> None:
        self.feed()
        ser = anomaly_serial()
        with self.assertRaises(mirror_real.OrcaReadbackInvalid) as cm:
            self.run_main(mirror_real.main, ["--nero-can", self.channel, "--orca-model-path", self.hand,
                                             "--print-hz", "50"], self.mirror_patches(ser))
        for motor_id, joint in ANOMALY_JOINTS.items():
            self.assertIn(f"motor {motor_id} / {joint}", str(cm.exception.code))
        nero = VirtualReadOnlyNero.instances[0]
        self.assertTrue(nero.connected and nero.closed)
        self.assertIsNone(nero._robot)
        self.assertEqual(ser.instructions(), {2})
        self.assertFalse(ser.is_open)
        self.assert_bus_silent()

    def test_mirror_valid_reading_prints_no_invalid(self) -> None:
        self.feed()
        ser = ServoSerial()
        out = self.run_main(mirror_real.main, ["--nero-can", self.channel, "--orca-model-path", self.hand,
                                               "--print-hz", "50"], self.mirror_patches(ser))
        self.assertIn("orca:", out)
        self.assertNotIn("INVALID", out)
        self.assertEqual(ser.instructions(), {2})
        self.assertFalse(ser.is_open)
        self.assert_bus_silent()

    def test_real_follow_refuses_the_arm_on_anomaly(self) -> None:
        nero = SpyNero(self.events)
        ser = anomaly_serial()
        patches = self.rf_patches(*self.orca_spy(ser),
                                  mock.patch.object(combined_sink, "PyAgxNero", lambda channel: nero),
                                  mock.patch("builtins.input", return_value=rf.REAL_CONFIRM_WORD))
        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "no complete Orca feedback"):
                self.run_main(rf.main, self.rf_argv("real", "shadow", path=self.hand), patches)
        self.assertEqual(nero.connect_calls, 0)
        self.assertFalse(nero.enabled)
        self.assertEqual(nero.sent, [])
        self.assertEqual(ser.instructions(), {2})
        self.assertFalse(ser.is_open)
        self.assert_bus_silent()


if __name__ == "__main__":
    unittest.main()
