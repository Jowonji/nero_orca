"""H1-ORCA-READBACK-03: the valid-reading boundary is the calibrated motor range and the joint ROM
themselves (no ±5° allowance), and the read-only mirror never shows a default or held hand pose as
the real hand.

- Boundary: every motor at its lower / upper calibrated limit (nearest inside tick on the fake port)
  is valid with the SDK's own joint value; the exact limit values are checked on the conversion.
- Near overrun: one tick outside, readings the old ±5° allowance passed, and motor 4 at 480 ticks
  (27.97 deg, ROM upper 25 deg) / 450 ticks are INVALID and never published as feedback.
- Mirror: no viewer before a complete valid first reading; a partial / total read failure or a
  conversion exception while mirroring stops it without applying the reading; resources close.
All on a fake Feetech port and a python-can virtual bus: READ packets only, no CAN frame."""

from __future__ import annotations

import io
import math
import unittest
from unittest import mock

import numpy as np

import combined_sink
import hardware
import mirror_real
from combined_sink import CombinedNeroOrcaSink
from hardware import ORCA_JOINT_ROM_EPS_DEG, ORCA_MOTOR_LIMIT_EPS_RAD, ReadOnlyOrcaHand, orca_readback_issues
from tests import test_h0_integration as h0_int  # module ref: its TestCases are not re-collected here
from tests.h0_fakes import ServoSerial, VirtualReadOnlyNero, cleanup_hand_config, hand_config_path, servo_port
from tests.test_h0_integration import EntryRig, SpyNero
from tracker import real_follow as rf

TPR = 4096 / (2 * np.pi)  # ticks per rad


def tearDownModule() -> None:
    cleanup_hand_config()


class Rig(unittest.TestCase):
    def make(self, ser: ServoSerial) -> ReadOnlyOrcaHand:
        with mock.patch.object(ReadOnlyOrcaHand, "_open_port", servo_port(ser)):
            dev = ReadOnlyOrcaHand(hand_config_path())
            dev.connect()
        self.addCleanup(dev.close)
        return dev

    def sdk_joint_deg(self, dev: ReadOnlyOrcaHand) -> dict:
        dev._hand._motor_client = dev._client
        try:
            return dict(dev._hand.get_joint_position().as_dict())
        finally:
            dev._hand._motor_client = None

    @staticmethod
    def limits(dev: ReadOnlyOrcaHand) -> dict[int, tuple[float, float]]:
        return {m: tuple(v) for m, v in dev._hand.motor_limits_dict.items()}

    @staticmethod
    def inside_ticks(lo: float, hi: float) -> tuple[int, int]:
        """Nearest ticks inside [lo, hi] (a tick-valued limit is its own tick: float32 storage)."""
        return math.ceil(lo * TPR - 1e-3), math.floor(hi * TPR + 1e-3)

    def assert_reads_only(self, ser: ServoSerial) -> None:
        self.assertTrue(ser.written)
        self.assertEqual(ser.instructions() - hardware.FEETECH_READ_INSTRUCTIONS, set())


class BoundaryValidTest(Rig):
    def test_every_motor_at_both_calibrated_limits_is_valid_and_unchanged(self) -> None:
        probe = self.make(ServoSerial())
        limits = self.limits(probe)
        cfg = probe.config
        for side in (0, 1):
            for offset, label in ((0, "limit tick"), (1, "one tick inside")):
                raws = {}
                for m, (lo, hi) in limits.items():
                    lo_t, hi_t = self.inside_ticks(lo, hi)
                    raws[m] = lo_t + offset if side == 0 else hi_t - offset
                with self.subTest(side="lower" if side == 0 else "upper", case=label):
                    ser = ServoSerial(raws=raws)
                    dev = self.make(ser)
                    deg = dev.read_deg()
                    self.assertEqual(dev.readback_issues, {})
                    self.assertEqual(deg, self.sdk_joint_deg(dev))  # the SDK conversion, unchanged
                    self.assertTrue(all(v == 0.0 for v in dev._hand._wrap_offsets_dict.values()))
                    for joint, value in deg.items():  # inside the joint ROM too
                        lo_r, hi_r = cfg.joint_roms_dict[joint]
                        self.assertTrue(lo_r - ORCA_JOINT_ROM_EPS_DEG <= value <= hi_r + ORCA_JOINT_ROM_EPS_DEG,
                                        (joint, value))
                    self.assert_reads_only(ser)

    def test_tick_limits_map_to_rom_ends(self) -> None:
        # a tick-valued motor limit reads back as the joint ROM end (within the representation tolerance)
        probe = self.make(ServoSerial())
        cfg = probe.config
        for m, (lo, hi) in self.limits(probe).items():
            joint = cfg.motor_to_joint_dict[m]
            if abs(lo * TPR - round(lo * TPR)) > 1e-3:
                continue  # wrist lower limit is an averaged value (2463.4 ticks): not tick-representable
            ser = ServoSerial(raws={m: round(lo * TPR)})
            deg = self.make(ser).read_deg()[joint]
            lo_r, hi_r = cfg.joint_roms_dict[joint]
            end = hi_r if cfg.joint_inversion_dict.get(joint, False) else lo_r
            self.assertAlmostEqual(deg, end, delta=ORCA_JOINT_ROM_EPS_DEG, msg=joint)

    def test_exact_limit_values_on_the_conversion(self) -> None:
        """Boundary values themselves (not tick-representable for the wrist) on the conversion."""
        dev = self.make(ServoSerial())
        dev.read_deg()  # wraps computed: all 0 at mid range
        hand, cfg = dev._hand, dev.config
        mids = np.array([sum(hand.motor_limits_dict[m]) / 2 for m in cfg.motor_ids])
        for i, m in enumerate(cfg.motor_ids):
            lo, hi = hand.motor_limits_dict[m]
            joint = cfg.motor_to_joint_dict[m]
            for value, valid in ((lo, True), (hi, True),
                                 (lo - 0.5 * ORCA_MOTOR_LIMIT_EPS_RAD, True),
                                 (hi + 0.5 * ORCA_MOTOR_LIMIT_EPS_RAD, True),
                                 (lo - 2 * ORCA_MOTOR_LIMIT_EPS_RAD, False),
                                 (hi + 2 * ORCA_MOTOR_LIMIT_EPS_RAD, False)):
                pos = mids.copy()
                pos[i] = value
                deg = hand._motor_to_joint_pos(pos)
                with self.subTest(motor=m, value=value):
                    issues = orca_readback_issues(hand, pos, deg)
                    self.assertEqual(joint not in issues, valid)
                    if valid and value in (lo, hi):
                        lo_r, hi_r = cfg.joint_roms_dict[joint]
                        self.assertTrue(lo_r - ORCA_JOINT_ROM_EPS_DEG <= deg[joint] <= hi_r + ORCA_JOINT_ROM_EPS_DEG)

    def test_joint_rom_bound_on_its_own(self) -> None:
        dev = self.make(ServoSerial())
        dev.read_deg()
        hand, cfg = dev._hand, dev.config
        pos = np.array([sum(hand.motor_limits_dict[m]) / 2 for m in cfg.motor_ids])  # motors in range
        base = hand._motor_to_joint_pos(pos)
        for joint, (lo_r, hi_r) in cfg.joint_roms_dict.items():
            for value, valid in ((lo_r, True), (hi_r, True), (lo_r - 0.5 * ORCA_JOINT_ROM_EPS_DEG, True),
                                 (hi_r + 0.5 * ORCA_JOINT_ROM_EPS_DEG, True), (lo_r - 0.01, False),
                                 (hi_r + 0.01, False), (hi_r + 4.9, False)):
                with self.subTest(joint=joint, value=value):
                    issues = orca_readback_issues(hand, pos, {**base, joint: value})
                    self.assertEqual(joint not in issues, valid)
                    if not valid:
                        self.assertIn("outside range", issues[joint]["reason"])


class NearOverrunInvalidTest(Rig):
    def test_one_tick_and_old_allowance_outside_are_invalid(self) -> None:
        probe = self.make(ServoSerial())
        limits = self.limits(probe)
        # one tick inside what the old ±5° allowance passed (46-48 ticks) -> 45-47 ticks outside
        old_allowance = {m: int(5.0 * abs(probe._hand.calibration.joint_to_motor_ratios_dict[m]) * TPR) - 1
                         for m in limits}
        for m, (lo, hi) in limits.items():
            lo_t, hi_t = self.inside_ticks(lo, hi)
            joint = probe.config.motor_to_joint_dict[m]
            for tick, case in ((lo_t - 1, "one tick below"), (hi_t + 1, "one tick above"),
                               (lo_t - old_allowance[m], "old allowance below"),
                               (hi_t + old_allowance[m], "old allowance above")):
                with self.subTest(motor=m, case=case, tick=tick):
                    ser = ServoSerial(raws={m: tick})
                    dev = self.make(ser)
                    deg = dev.read_deg()
                    self.assertEqual(set(dev.readback_issues), {joint})
                    info = dev.readback_issues[joint]
                    self.assertEqual(info["kind"], "range")
                    self.assertTrue(info["near_range"])  # diagnostic label only
                    self.assertIn("still INVALID", info["reason"])
                    self.assertTrue(math.isnan(deg[joint]))  # not published as feedback
                    self.assert_reads_only(ser)

    def test_motor4_480_and_450_ticks(self) -> None:
        for tick, joint_deg, near in ((480, 27.967, True), (450, 31.15, False)):
            with self.subTest(tick=tick):
                ser = ServoSerial(raws={4: tick})
                dev = self.make(ser)
                sdk = self.sdk_joint_deg(dev)
                self.assertAlmostEqual(sdk["index_abd"], joint_deg, delta=0.01)  # SDK alone: > 25 deg ROM
                deg = dev.read_deg()
                info = dev.readback_issues["index_abd"]
                self.assertTrue(math.isnan(deg["index_abd"]))
                self.assertEqual((info["motor_id"], info["kind"], info["near_range"]), (4, "range", near))
                self.assertAlmostEqual(info["joint_deg"], joint_deg, delta=0.01)  # diagnostics keep the value
                self.assertIn("ticks", info["reason"])
                self.assertEqual(set(dev.readback_issues), {"index_abd"})

    def test_output_never_carries_an_invalid_value(self) -> None:
        # OrcaOutput (what the sinks read) gets NaN for the joint, i.e. no feedback
        ser = ServoSerial(raws={4: 480})
        dev = self.make(ser)
        out = hardware.OrcaOutput("shadow", dev)
        out.refresh()
        self.assertTrue(math.isnan(out.deg["index_abd"]))
        self.assertEqual(set(out.readback_issues), {"index_abd"})


class StrictSinkTest(Rig):
    """``CombinedNeroOrcaSink(strict_hand_feedback=True)`` with a sim Nero and the read-only hand."""

    def sink(self, ser: ServoSerial) -> CombinedNeroOrcaSink:
        sink = CombinedNeroOrcaSink(nero_output="sim", orca_output="shadow", orca_model_path=hand_config_path(),
                                    show_viewer=False, strict_hand_feedback=True)
        self.addCleanup(sink.close)
        patch = mock.patch.object(ReadOnlyOrcaHand, "_open_port", servo_port(ser))
        patch.start()
        self.addCleanup(patch.stop)
        return sink

    def hand_qpos(self, sink) -> dict:
        return {j: float(sink._data.qpos[a]) for j, a in sink._orca_qpos_adr.items()}

    def test_connect_refuses_invalid_first_reading_before_drawing(self) -> None:
        for raws, silent in (({4: 480}, ()), ({}, {5}), ({}, range(1, 18))):
            ser = ServoSerial(raws=raws, silent=silent)
            sink = self.sink(ser)
            with self.subTest(raws=raws, silent=silent):
                with mock.patch.object(CombinedNeroOrcaSink, "_settle") as settle, \
                        mock.patch.object(CombinedNeroOrcaSink, "_open_viewer") as viewer:
                    with self.assertRaises(combined_sink.HandFeedbackInvalid):
                        sink.connect()
                self.assertEqual((settle.call_count, viewer.call_count), (0, 0))
                sink.close()
                self.assertFalse(ser.is_open)
                self.assert_reads_only(ser)

    def test_invalid_reading_while_mirroring_is_not_applied(self) -> None:
        for why in ("one joint", "all joints", "out of range"):
            ser = ServoSerial()
            sink = self.sink(ser)
            sink.connect()
            sink.refresh()
            before = self.hand_qpos(sink)
            with self.subTest(why=why):
                if why == "one joint":
                    ser.silent = {5}
                elif why == "all joints":
                    ser.silent_all = True
                else:
                    ser.raws[4] = 480
                with mock.patch.object(CombinedNeroOrcaSink, "_advance") as advance:
                    sink.refresh()
                self.assertEqual(advance.call_count, 0)  # the mirror is not updated with it
                self.assertIsNotNone(sink.hand_feedback_error)
                self.assertTrue(sink._viewer_stop.is_set())
                self.assertEqual(self.hand_qpos(sink), before)
                n = len(ser.written)
                sink.refresh()  # stopped: no further read, no update
                self.assertEqual(len(ser.written), n)
                sink.close()
                self.assertFalse(ser.is_open)
                self.assert_reads_only(ser)

    def test_viewer_loop_draws_nothing_after_a_stop(self) -> None:
        ser = ServoSerial()
        sink = self.sink(ser)
        sink.connect()
        vis = mock.MagicMock()
        vis.is_running.return_value = True
        sink._viewer, sink._viewer_data, sink._ghost_data = vis, sink._data, sink._data
        sink.hand_feedback_error = "missing/NaN joints ['middle_abd']"
        sink._viewer_stop.clear()
        sink._viewer_loop()
        vis.sync.assert_not_called()
        sink._viewer = None

    def test_non_strict_sink_unchanged(self) -> None:
        # real_follow / recording keep their own gating: a NaN joint keeps its last valid pose
        ser = ServoSerial()
        sink = CombinedNeroOrcaSink(nero_output="sim", orca_output="shadow", orca_model_path=hand_config_path(),
                                    show_viewer=False)
        self.addCleanup(sink.close)
        with mock.patch.object(ReadOnlyOrcaHand, "_open_port", servo_port(ser)):
            sink.connect()
        ser.silent = {5}
        sink.refresh()
        self.assertIsNone(sink.hand_feedback_error)
        sink.close()


class MirrorEntryInvalidTest(EntryRig):
    def argv(self) -> list[str]:
        return ["--nero-can", self.channel, "--orca-model-path", self.hand, "--print-hz", "50"]

    def patches(self, ser: ServoSerial, frames: int = 3, extra=()):
        return [*h0_int.MirrorRealTest.patches(self, ser, frames=frames), *extra]

    def assert_closed_read_only(self, ser: ServoSerial) -> None:
        nero = VirtualReadOnlyNero.instances[0]
        self.assertTrue(nero.closed)
        self.assertIsNone(nero._robot)
        self.assertTrue(ser.instructions() <= {2})  # READ only (none if it failed before the first read)
        self.assertFalse(ser.is_open)
        self.assert_bus_silent()

    def test_no_viewer_before_a_valid_first_reading(self) -> None:
        for raws, silent in (({4: 480}, ()), ({4: 450}, ()), ({}, {9})):
            VirtualReadOnlyNero.instances = []
            self.feed()
            ser = ServoSerial(raws=raws, silent=silent)
            opened = mock.Mock()
            with self.subTest(raws=raws, silent=silent):
                with self.assertRaises(mirror_real.OrcaReadbackInvalid) as cm:
                    self.run_main(mirror_real.main, self.argv(),
                                  self.patches(ser, extra=[mock.patch.object(CombinedNeroOrcaSink, "_open_viewer",
                                                                             opened)]))
                opened.assert_not_called()
                self.assertIn("first reading", str(cm.exception.code))
                self.assert_closed_read_only(ser)

    def test_viewer_opens_only_on_a_complete_valid_reading(self) -> None:
        self.feed()
        ser = ServoSerial()
        seen = []

        def opened(sink, *a):
            deg = sink._orca.deg
            seen.append(not sink.orca_readback_issues and all(math.isfinite(v) for v in deg.values()))

        self.run_main(mirror_real.main, self.argv(),
                      self.patches(ser, extra=[mock.patch.object(CombinedNeroOrcaSink, "_open_viewer", opened)]))
        self.assertEqual(seen, [True])
        self.assert_closed_read_only(ser)

    def run_failing_midway(self, ser: ServoSerial, fail) -> tuple[BaseException, list]:
        """mirror_real.main where ``fail(ser)`` is applied from the 3rd hand reading on; records whether
        every mirror update (``_advance``) saw a complete, valid hand reading."""
        real_read = ReadOnlyOrcaHand.read_deg
        real_advance = CombinedNeroOrcaSink._advance
        calls = {"n": 0}
        applied = []

        def read_deg(dev):
            calls["n"] += 1
            if calls["n"] >= 3:
                fail(ser)
            return real_read(dev)

        def advance(sink, *a, **kw):
            deg = sink._orca.deg or {}
            applied.append(bool(deg) and all(math.isfinite(v) for v in deg.values()))
            return real_advance(sink, *a, **kw)

        extra = [mock.patch.object(ReadOnlyOrcaHand, "read_deg", read_deg),
                 mock.patch.object(CombinedNeroOrcaSink, "_advance", advance)]
        with self.assertRaises(BaseException) as cm:
            self.run_main(mirror_real.main, self.argv(), self.patches(ser, frames=20, extra=extra))
        return cm.exception, applied

    def test_read_failure_while_mirroring_stops(self) -> None:
        def one(ser):
            ser.silent = {5}

        def every(ser):
            ser.silent_all = True

        def overrun(ser):
            ser.raws[4] = 480

        for name, fail, text in (("one joint", one, "communication failure"),
                                 ("all joints", every, "communication failure"),
                                 ("near overrun", overrun, "still INVALID")):
            VirtualReadOnlyNero.instances = []
            self.feed()
            ser = ServoSerial()
            with self.subTest(name=name):
                exc, applied = self.run_failing_midway(ser, fail)
                self.assertIsInstance(exc, mirror_real.OrcaReadbackInvalid)
                self.assertIn("while mirroring", str(exc.code))
                self.assertIn(text, str(exc.code))
                self.assertTrue(applied and all(applied))  # an invalid reading never reached the mirror
                self.assert_closed_read_only(ser)

    def test_conversion_exception_closes_everything(self) -> None:
        for at in (1, 3):  # 1: during connect (partial start, Nero already open), 3: while mirroring
            VirtualReadOnlyNero.instances = []
            self.feed()
            ser = ServoSerial()
            real_read = ReadOnlyOrcaHand.read_deg
            calls = {"n": 0}

            def read_deg(dev, at=at):
                calls["n"] += 1
                if calls["n"] >= at:
                    raise ValueError("conversion failed")
                return real_read(dev)

            with self.subTest(at=at):
                with self.assertRaisesRegex(ValueError, "conversion failed"):
                    self.run_main(mirror_real.main, self.argv(),
                                  self.patches(ser, frames=20,
                                               extra=[mock.patch.object(ReadOnlyOrcaHand, "read_deg", read_deg)]))
                self.assert_closed_read_only(ser)


class RealFollowNearOverrunTest(EntryRig):
    def test_near_overrun_first_reading_keeps_the_arm_off(self) -> None:
        for raws in ({4: 480}, {4: 450}, {13: 3594}):
            nero = SpyNero(self.events)
            ser = ServoSerial(raws=raws)
            patches = self.rf_patches(*self.orca_spy(ser),
                                      mock.patch.object(combined_sink, "PyAgxNero", lambda channel: nero),
                                      mock.patch("builtins.input", return_value=rf.REAL_CONFIRM_WORD))
            with self.subTest(raws=raws), mock.patch("sys.stderr", io.StringIO()):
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
