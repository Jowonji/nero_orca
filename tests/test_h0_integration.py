"""H0-INTEGRATION-02: the real entry points (``tracker.real_follow.main``, ``mirror_real.main``) with
their actual CLI arguments, down to the SDK boundary: the read-only pyAgxArm Nero on a python-can
``virtual`` bus fed by a fake arm, the read-only orca_core hand on a fake servo port. A hardware Nero
in real mode is a spy device (``hardware.FakeNero``); nothing here opens a device."""

from __future__ import annotations

import io
import itertools
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

import combined_sink
import hardware
import mirror_real
from hardware import FakeNero, FakeOrca, ReadOnlyOrcaHand
from limits import REST_QPOS
from tests.h0_fakes import (BusRecorder, NeroFeeder, ServoSerial, StubVut, VirtualReadOnlyNero, cleanup_hand_config,
                            hand_config_path, servo_port)
from tracker import real_follow as rf
from tracker.calibration import TrackerCalibration

_CHANNELS = itertools.count()


def tearDownModule() -> None:
    cleanup_hand_config()


class SpyNero(FakeNero):
    """Hardware Nero stand-in for real mode: records the call order into a shared event list."""

    def __init__(self, events: list, q0=None) -> None:
        super().__init__(np.array(REST_QPOS if q0 is None else q0, dtype=np.float64))
        self.events = events
        self.connect_calls = 0

    def connect(self) -> None:
        self.connect_calls += 1
        self.events.append("nero.connect")
        super().connect()

    def enable(self, speed_percent: int) -> None:
        self.events.append("nero.enable")
        super().enable(speed_percent)

    def close(self) -> None:
        self.events.append("nero.close")
        super().close()


class EntryRig(unittest.TestCase):
    def setUp(self) -> None:
        self.channel = f"h0_int_{os.getpid()}_{next(_CHANNELS)}"
        self.events: list = []
        self.hand = hand_config_path()
        tmp = tempfile.TemporaryDirectory(prefix="h0_cal_")
        self.addCleanup(tmp.cleanup)
        self.cal = str(TrackerCalibration(serial="TRK1", yaw_rad=0.0).save(Path(tmp.name) / "cal.yaml"))
        VirtualReadOnlyNero.instances = []
        self.recorder = BusRecorder(self.channel)
        self.addCleanup(self.recorder.stop)
        self.feeder = None

    def feed(self) -> None:
        self.feeder = NeroFeeder(self.channel, np.array(REST_QPOS)).start()
        self.addCleanup(self.feeder.stop)

    def orca_spy(self, ser: ServoSerial, open_ok: bool = True):
        """ReadOnlyOrcaHand on ``ser``; connect calls go into the event list."""
        real_connect = ReadOnlyOrcaHand.connect
        events = self.events

        def connect(dev) -> None:
            events.append("orca.connect")
            real_connect(dev)

        return [mock.patch.object(ReadOnlyOrcaHand, "_open_port", servo_port(ser, open_ok)),
                mock.patch.object(ReadOnlyOrcaHand, "connect", connect)]

    def run_main(self, fn, argv, patches=()) -> str:
        out = io.StringIO()
        with contextlib_exit(patches), redirect_stdout(out):
            fn(argv)
        return out.getvalue()

    def assert_bus_silent(self) -> None:
        import time

        time.sleep(0.1)
        self.assertEqual(self.recorder.foreign(), [], "a frame from this process reached the CAN bus")

    def rf_argv(self, nero="shadow", orca="shadow", path=None, seconds=0.6) -> list[str]:
        argv = ["--nero-output", nero, "--orca-output", orca, "--table-z-cm", "2", "--nero-can", self.channel,
                "--config", self.cal, "--no-viewer", "--no-keys", "--seconds", str(seconds)]
        return argv + (["--orca-model-path", path] if path else [])

    def rf_patches(self, *extra):
        return [mock.patch.object(combined_sink, "ReadOnlyAgxNero", VirtualReadOnlyNero),
                mock.patch.object(rf, "VutClient", StubVut),
                mock.patch.object(hardware, "NERO_CONNECT_TIMEOUT", 0.5), *extra]


class contextlib_exit:
    """Enter a list of context managers (patches) in order."""

    def __init__(self, cms) -> None:
        self._cms = list(cms)
        self._stack = None

    def __enter__(self):
        from contextlib import ExitStack

        self._stack = ExitStack()
        for cm in self._cms:
            self._stack.enter_context(cm)
        return self

    def __exit__(self, *exc):
        return self._stack.__exit__(*exc)


class RealFollowCliConfigTest(EntryRig):
    """The CLI's --orca-model-path reaches the sink; a missing or wrong config stops before connecting."""

    def test_bad_or_missing_hand_config_refused_before_connect(self) -> None:
        bad_yaml = Path(tempfile.mkdtemp(prefix="h0_bad_")) / "config.yaml"
        self.addCleanup(lambda: bad_yaml.unlink(missing_ok=True))
        bad_yaml.write_text("motor_type: [unclosed\n")
        sdk_default = str(combined_sink._orca_core_config_path("right"))
        cases = {
            "required": None,
            "no such config": "/nonexistent/hand/config.yaml",
            "unreadable": str(bad_yaml),
            "calibration incomplete": sdk_default,  # the SDK's default model: not this hand
        }
        for combo in (("sim", "shadow"), ("shadow", "shadow"), ("real", "shadow")):
            for why, path in cases.items():
                ser = ServoSerial()
                factory = mock.Mock(side_effect=AssertionError("Nero device created"))
                with self.subTest(combo=combo, why=why), \
                        mock.patch.object(combined_sink, "PyAgxNero", factory), \
                        mock.patch.object(combined_sink, "CombinedNeroOrcaSink",
                                          mock.Mock(side_effect=AssertionError("sink built"))), \
                        mock.patch("builtins.input", mock.Mock(side_effect=AssertionError("asked to confirm"))), \
                        mock.patch("sys.stderr", io.StringIO()) as err:
                    with self.assertRaises(SystemExit):
                        self.run_main(rf.main, self.rf_argv(*combo, path=path), self.orca_spy(ser))
                    self.assertIn(why, err.getvalue())
                    self.assertEqual((ser.written, self.events), ([], []))
        self.assert_bus_silent()

    def test_shadow_shadow_runs_reads_only_and_cleans_up(self) -> None:
        self.feed()
        ser = ServoSerial()
        out = self.run_main(rf.main, self.rf_argv(path=self.hand), self.rf_patches(*self.orca_spy(ser)))
        self.assertIn("'dispatch': ", out)
        dispatch = int(out.split("'dispatch': ")[1].split(",")[0].split("}")[0])
        self.assertGreater(dispatch, 3)  # complete hand readings every tick → IK steps ran
        self.assertEqual(self.events, ["orca.connect"])  # hand first
        nero = VirtualReadOnlyNero.instances[0]
        self.assertTrue(nero.connected and nero.closed)
        self.assertIsNone(nero._robot)
        self.assertEqual(ser.instructions(), {2})  # READ only
        self.assertFalse(ser.is_open)  # closed at exit
        self.assert_bus_silent()

    def test_sim_shadow_uses_the_given_hand_config(self) -> None:
        ser = ServoSerial()
        seen = []
        real_init = ReadOnlyOrcaHand.__init__

        def init(dev, path=None):
            seen.append(path)
            real_init(dev, path)

        self.run_main(rf.main, self.rf_argv("sim", "shadow", path=self.hand, seconds=0.3),
                      self.rf_patches(*self.orca_spy(ser), mock.patch.object(ReadOnlyOrcaHand, "__init__", init)))
        self.assertEqual(seen, [self.hand])
        self.assertEqual(ser.instructions(), {2})
        self.assertFalse(ser.is_open)


class RealFollowPartialStartTest(EntryRig):
    """Partial start through main(): the hand is connected and must read completely before the Nero is
    connected (real: enabled). On failure nothing is enabled or written and opened resources close."""

    def real_patches(self, nero: SpyNero, ser: ServoSerial, open_ok: bool = True):
        return self.rf_patches(*self.orca_spy(ser, open_ok),
                               mock.patch.object(combined_sink, "PyAgxNero", lambda channel: nero),
                               mock.patch("builtins.input", return_value=rf.REAL_CONFIRM_WORD))

    def test_real_shadow_hand_failures_never_enable_the_arm(self) -> None:
        for why, ser, open_ok in (("port", ServoSerial(), False), ("silent", ServoSerial(silent=range(1, 18)), True),
                                  ("one motor", ServoSerial(silent={5}), True)):
            self.events.clear()
            nero = SpyNero(self.events)
            with self.subTest(why=why):
                with self.assertRaises((OSError, RuntimeError)) as cm:
                    self.run_main(rf.main, self.rf_argv("real", "shadow", path=self.hand),
                                  self.real_patches(nero, ser, open_ok))
                if why != "port":
                    self.assertIn("no complete Orca feedback", str(cm.exception))
                self.assertEqual(nero.connect_calls, 0)
                self.assertFalse(nero.enabled)
                self.assertEqual(nero.sent, [])
                self.assertTrue(ser.instructions() <= {2})
                self.assertFalse(ser.is_open and open_ok)  # an opened port is closed again

    def test_real_shadow_start_order_and_clean_exit(self) -> None:
        nero = SpyNero(self.events)
        ser = ServoSerial()
        self.run_main(rf.main, self.rf_argv("real", "shadow", path=self.hand, seconds=0.5),
                      self.real_patches(nero, ser))
        self.assertEqual(self.events[:3], ["orca.connect", "nero.connect", "nero.enable"])
        self.assertEqual(self.events[-1], "nero.close")
        for q in nero.sent:  # clutch open: only holds at the start pose
            np.testing.assert_allclose(q, REST_QPOS, atol=1e-9)
        self.assertEqual(ser.instructions(), {2})
        self.assertFalse(ser.is_open)

    def test_nero_without_feedback_after_hand(self) -> None:
        ser = ServoSerial()  # shadow/shadow, no fake arm on the bus
        with self.assertRaisesRegex(RuntimeError, "no Nero joint feedback"):
            self.run_main(rf.main, self.rf_argv(path=self.hand), self.rf_patches(*self.orca_spy(ser)))
        nero = VirtualReadOnlyNero.instances[0]
        self.assertTrue(nero.closed)
        self.assertIsNone(nero._robot)
        self.assertEqual(ser.instructions(), {2})
        self.assertFalse(ser.is_open)
        self.assert_bus_silent()

    def test_legacy_order_unchanged(self) -> None:
        cfg = hardware_cfg()
        nero = SpyNero(self.events)
        orca = FakeOrca(cfg, {j: float(v) for j, v in cfg.neutral_position.items()})
        sink = combined_sink.CombinedNeroOrcaSink(nero_output="shadow", orca_output="shadow", show_viewer=False,
                                                  nero_device=nero, orca_device=orca)
        with mock.patch.object(orca, "connect", lambda: self.events.append("orca.connect")):
            sink.connect()
        sink.close()
        self.assertEqual(self.events[:2], ["nero.connect", "orca.connect"])


def hardware_cfg():
    from orca_core import OrcaHandConfig

    return OrcaHandConfig.from_config_path(config_path=hand_config_path())


class MirrorRealTest(EntryRig):
    """``mirror_real.py`` (H1 candidate) with its CLI: reads only, and close() after any partial start."""

    def patches(self, ser: ServoSerial, open_ok: bool = True, frames: int = 3):
        counter = itertools.count()

        class HeadlessSink(combined_sink.CombinedNeroOrcaSink):
            def __init__(self, **kw):
                kw["show_viewer"] = False
                super().__init__(**kw)

            @property
            def viewer_running(self) -> bool:
                return next(counter) < frames

        return [mock.patch.object(combined_sink, "ReadOnlyAgxNero", VirtualReadOnlyNero),
                mock.patch.object(mirror_real, "CombinedNeroOrcaSink", HeadlessSink),
                mock.patch.object(hardware, "NERO_CONNECT_TIMEOUT", 0.5), *self.orca_spy(ser, open_ok)]

    def argv(self) -> list[str]:
        return ["--nero-can", self.channel, "--orca-model-path", self.hand, "--print-hz", "50"]

    def test_success_reads_only_and_closes(self) -> None:
        self.feed()
        ser = ServoSerial()
        out = self.run_main(mirror_real.main, self.argv(), self.patches(ser))
        self.assertIn("orca:", out)
        nero = VirtualReadOnlyNero.instances[0]
        self.assertTrue(nero.closed)
        self.assertIsNone(nero._robot)
        self.assertEqual(ser.instructions(), {2})
        self.assertFalse(ser.is_open)
        self.assert_bus_silent()

    def test_orca_open_failure_after_nero_closes_everything(self) -> None:
        self.feed()
        ser = ServoSerial()
        with self.assertRaises(OSError):
            self.run_main(mirror_real.main, self.argv(), self.patches(ser, open_ok=False))
        nero = VirtualReadOnlyNero.instances[0]
        self.assertTrue(nero.connected and nero.closed)  # was left open before (connect outside try)
        self.assertIsNone(nero._robot)
        self.assertEqual(ser.written, [])
        self.assert_bus_silent()

    def test_nero_without_feedback_closes(self) -> None:
        ser = ServoSerial()
        with self.assertRaisesRegex(RuntimeError, "no Nero joint feedback"):
            self.run_main(mirror_real.main, self.argv(), self.patches(ser))
        nero = VirtualReadOnlyNero.instances[0]
        self.assertTrue(nero.closed)
        self.assertEqual(ser.written, [])  # the hand was not connected yet
        self.assert_bus_silent()

    def test_hand_silent_mirror_still_reads_only(self) -> None:
        self.feed()
        ser = ServoSerial(silent=range(1, 18))
        # H1-ORCA-READBACK-02: an incomplete first reading stops the mirror (no default pose shown)
        with self.assertRaises(mirror_real.OrcaReadbackInvalid):
            self.run_main(mirror_real.main, self.argv(), self.patches(ser))
        nero = VirtualReadOnlyNero.instances[0]
        self.assertTrue(nero.closed)
        self.assertEqual(ser.instructions(), {2})
        self.assertFalse(ser.is_open)
        self.assert_bus_silent()


if __name__ == "__main__":
    unittest.main()
