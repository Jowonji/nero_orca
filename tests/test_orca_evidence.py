"""H1-ORCA-READBACK-05: 17-axis readback evidence of the read-only Orca, one record per reading.

Driver (``ReadOnlyOrcaHand.last_sample`` / ``on_sample``) and ``mirror_real --orca-evidence`` on a fake
Feetech port and a python-can virtual bus: normal 17 axes, a first reading mixing a negative tick,
out-of-range axes and a silent motor, consecutive sample ids, and reading == record. READ only, no
CAN frame; the existing boundary and mirror stop behaviour is unchanged."""

from __future__ import annotations

import io
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import mirror_real
from hardware import ReadOnlyOrcaHand
from tests import test_h0_integration as h0_int  # module ref: its TestCases are not re-collected here
from tests.h0_fakes import (ServoSerial, VirtualReadOnlyNero, calibrated_mid_ticks, cleanup_hand_config,
                            hand_config_path, register, servo_port)
from tests.test_h0_integration import EntryRig

# first reading: negative tick (motor 2), near overrun (4: 480), the H1 pattern (5, 6, 13), silent 9
MIXED = {2: 0x8000 | 130, 4: 480, 5: register(5.551), 6: register(5.536), 13: register(0.756)}
MIXED_TICKS = {2: -130, 4: 480, 5: 3619, 6: 3609, 13: 493}
SILENT = {9}


def tearDownModule() -> None:
    cleanup_hand_config()


class CountingSerial(ServoSerial):
    """Changes motor 3's register after the first full 17-motor pass (the SDK's extra wrap READ)."""

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.passes = 0

    def write(self, data) -> int:
        n = super().write(data)
        if bytes(data)[2] == 17 and bytes(data)[4] == 2:
            self.passes += 1
            if self.passes == 1:
                self.raws[3] = self.raws[3] + 7
        return n


class DriverEvidenceTest(unittest.TestCase):
    def make(self, ser: ServoSerial) -> ReadOnlyOrcaHand:
        with mock.patch.object(ReadOnlyOrcaHand, "_open_port", servo_port(ser)):
            dev = ReadOnlyOrcaHand(hand_config_path())
            dev.connect()
        self.addCleanup(dev.close)
        return dev

    def by_motor(self, sample: dict) -> dict[int, dict]:
        return {m["motor_id"]: m for m in sample["motors"]}

    def test_normal_17_axes(self) -> None:
        ser = ServoSerial()
        dev = self.make(ser)
        deg = dev.read_deg()
        s = dev.last_sample
        self.assertEqual((s["seq"], s["valid"], s["bus_reads"]), (1, True, 2))  # + the SDK's wrap READ
        motors = self.by_motor(s)
        self.assertEqual(sorted(motors), list(range(1, 18)))
        mid = calibrated_mid_ticks()
        for m, rec in motors.items():
            self.assertEqual(rec["tick"], mid[m])
            self.assertIsInstance(rec["tick"], int)
            self.assertTrue(rec["response"] and rec["valid"])
            self.assertEqual(rec["joint"], dev.config.motor_to_joint_dict[m])
            self.assertAlmostEqual(rec["raw_rad"], mid[m] * 2 * math.pi / 4096, places=12)
            self.assertEqual((rec["wrap_rad"], rec["corrected_rad"]), (0.0, rec["raw_rad"]))
            self.assertEqual(rec["published_deg"], rec["sdk_joint_deg"])
            self.assertEqual(rec["published_deg"], deg[rec["joint"]])
            self.assertIsNone(rec["reason"])
        dev.read_deg()
        self.assertEqual((dev.last_sample["seq"], dev.last_sample["bus_reads"]), (2, 1))
        self.assertEqual(ser.instructions(), {2})

    def test_mixed_first_reading_keeps_all_17(self) -> None:
        ser = ServoSerial(raws=dict(MIXED), silent=SILENT)
        dev = self.make(ser)
        deg = dev.read_deg()
        s = dev.last_sample
        self.assertFalse(s["valid"])
        motors = self.by_motor(s)
        self.assertEqual(len(motors), 17)
        for m, tick in MIXED_TICKS.items():  # signed integer ticks of the response
            self.assertEqual(motors[m]["tick"], tick, m)
        rec = motors[9]  # no response: missing, not 0
        self.assertEqual((rec["response"], rec["tick"], rec["raw_rad"], rec["corrected_rad"], rec["sdk_joint_deg"],
                          rec["published_deg"], rec["valid"], rec["kind"]),
                         (False, None, None, None, None, None, False, "comm"))
        for m in (2, 4, 5, 6, 13):  # out of range: SDK value kept apart from the (missing) published one
            rec = motors[m]
            self.assertTrue(rec["response"])
            self.assertFalse(rec["valid"])
            self.assertEqual(rec["kind"], "range")
            self.assertIsNone(rec["published_deg"])
            self.assertIsNotNone(rec["sdk_joint_deg"])
            self.assertAlmostEqual(rec["corrected_rad"], rec["raw_rad"] - rec["wrap_rad"], places=12)
            self.assertTrue(math.isnan(deg[rec["joint"]]))
        self.assertAlmostEqual(motors[4]["sdk_joint_deg"], 27.967, delta=0.01)
        self.assertAlmostEqual(motors[5]["wrap_rad"], 2 * math.pi)
        valid = [m for m in motors.values() if m["valid"]]
        self.assertEqual(len(valid), 11)
        for rec in valid:
            self.assertEqual(rec["published_deg"], deg[rec["joint"]])
        self.assertEqual(set(dev.readback_issues), {motors[m]["joint"] for m in (2, 4, 5, 6, 9, 13)})
        self.assertEqual(ser.instructions(), {2})

    def test_ticks_are_the_samples_own_read(self) -> None:
        # the SDK's extra wrap READ (first conversion) must not overwrite the sample's ticks
        ser = CountingSerial()
        first = ser.raws[3]
        dev = self.make(ser)
        dev.read_deg()
        self.assertEqual(ser.passes, 2)
        self.assertEqual(self.by_motor(dev.last_sample)[3]["tick"], first)
        dev.read_deg()
        self.assertEqual(self.by_motor(dev.last_sample)[3]["tick"], first + 7)

    def test_consecutive_sample_ids_and_times(self) -> None:
        dev = self.make(ServoSerial())
        seen = []
        dev.on_sample = seen.append
        for _ in range(4):
            dev.read_deg()
            time.sleep(0.002)
        self.assertEqual([s["seq"] for s in seen], [1, 2, 3, 4])
        starts = [s["t_mono_start"] for s in seen]
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(len(set(starts)), 4)
        self.assertTrue(all(s["t_mono_start"] <= s["t_mono_read"] for s in seen))
        self.assertIs(seen[-1], dev.last_sample)


class MirrorEvidenceTest(EntryRig):
    def setUp(self) -> None:
        super().setUp()
        tmp = tempfile.TemporaryDirectory(prefix="h1_evidence_")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def argv(self, path) -> list[str]:
        return ["--nero-can", self.channel, "--orca-model-path", self.hand, "--print-hz", "50",
                "--orca-evidence", str(path)]

    def capture(self):
        """Patch read_deg to keep (published deg, sample) of every reading, as the driver produced them."""
        real = ReadOnlyOrcaHand.read_deg
        got = []

        def read_deg(dev):
            deg = real(dev)
            got.append((dict(deg), json.loads(json.dumps(dev.last_sample))))
            return deg

        return got, mock.patch.object(ReadOnlyOrcaHand, "read_deg", read_deg)

    def records(self, path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text().splitlines()]  # strict JSON, no NaN

    def test_valid_run_records_every_reading(self) -> None:
        self.feed()
        ser = ServoSerial()
        path = self.dir / "run1" / "orca.jsonl"
        got, patch = self.capture()
        out = self.run_main(mirror_real.main, self.argv(path),
                            [*h0_int.MirrorRealTest.patches(self, ser, frames=5), patch])
        recs = self.records(path)
        self.assertEqual(recs[0]["type"], "header")
        self.assertEqual(recs[0]["motor_ids"], list(range(1, 18)))
        self.assertEqual(len(recs[0]["calibration_sha256"]), 64)
        samples = [r for r in recs[1:]]
        self.assertTrue(all(r["type"] == "sample" for r in samples))
        self.assertEqual([r["seq"] for r in samples], list(range(1, len(samples) + 1)))
        self.assertEqual(len(samples), len(got))
        for rec, (deg, sample) in zip(samples, got):  # the record is the reading
            self.assertEqual({k: v for k, v in rec.items() if k != "type"}, sample)
            for m in rec["motors"]:
                self.assertEqual(m["published_deg"], deg[m["joint"]])
        self.assertIn(f"{len(samples)} sample(s)", out)
        self.assertEqual(ser.instructions(), {2})
        self.assertFalse(ser.is_open)
        self.assert_bus_silent()

    def test_invalid_first_reading_is_recorded_then_mirror_stops(self) -> None:
        self.feed()
        ser = ServoSerial(raws=dict(MIXED), silent=SILENT)
        path = self.dir / "orca_first.jsonl"
        with self.assertRaises(mirror_real.OrcaReadbackInvalid):
            self.run_main(mirror_real.main, self.argv(path), h0_int.MirrorRealTest.patches(self, ser))
        recs = self.records(path)
        self.assertEqual([r["type"] for r in recs], ["header", "sample"])
        sample = recs[1]
        self.assertEqual((sample["seq"], sample["valid"], len(sample["motors"])), (1, False, 17))
        motors = {m["motor_id"]: m for m in sample["motors"]}
        for m, tick in MIXED_TICKS.items():
            self.assertEqual(motors[m]["tick"], tick)
        self.assertEqual((motors[9]["response"], motors[9]["tick"]), (False, None))
        self.assertEqual(sum(m["valid"] for m in sample["motors"]), 11)
        nero = VirtualReadOnlyNero.instances[0]
        self.assertTrue(nero.closed)
        self.assertEqual(ser.instructions(), {2})
        self.assertFalse(ser.is_open)
        self.assert_bus_silent()

    def test_existing_file_is_never_overwritten(self) -> None:
        path = self.dir / "old.jsonl"
        path.write_text("previous log\n")
        ser = ServoSerial()
        with mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                self.run_main(mirror_real.main, self.argv(path), h0_int.MirrorRealTest.patches(self, ser))
        self.assertIn("never overwritten", str(cm.exception.code))
        self.assertEqual(path.read_text(), "previous log\n")
        self.assertEqual(ser.written, [])  # refused before anything connected
        self.assertEqual(VirtualReadOnlyNero.instances[0].connected, False)

    def test_needs_the_hardware_hand(self) -> None:
        for extra in (["--orca", "sim"], ["--fake"]):
            with self.subTest(extra=extra), mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit):
                    mirror_real.main(self.argv(self.dir / "x.jsonl") + extra)
                self.assertFalse((self.dir / "x.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
