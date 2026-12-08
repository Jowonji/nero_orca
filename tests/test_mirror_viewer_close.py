"""H1-ORCA-READBACK-04: ``mirror_real.main`` with a fake MuJoCo viewer (``launch_passive`` replaced),
the read-only Nero on a python-can virtual bus and the read-only hand on a fake Feetech port.

- Idle refresh exception in the viewer thread: no frame after it, the error reaches main(), and the
  viewer, the CAN device and the serial port are each closed exactly once.
- Normal user close, invalid first reading and invalid reading while mirroring: same resource checks.
- H1 raw encoder record path: what the existing read / diagnostic path provides per axis (and what it
  does not), on per-axis fake inputs with valid and invalid axes. No new recording feature."""

from __future__ import annotations

import contextlib
import io
import math
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import combined_sink
import hardware
import mirror_real
from hardware import ReadOnlyOrcaHand
from tests.h0_fakes import ServoSerial, VirtualReadOnlyNero, cleanup_hand_config, hand_config_path, register, servo_port
from tests.test_h0_integration import EntryRig

TPR = 4096 / (2 * np.pi)


def tearDownModule() -> None:
    cleanup_hand_config()


class FakeViewer:
    """Stand-in for mujoco's passive viewer handle: counts frames (sync) and close calls."""

    def __init__(self) -> None:
        self.running = True
        self.sync_calls = 0
        self.close_calls = 0
        self.cam = object()
        self.user_scn = mock.MagicMock()
        self.user_scn.ngeom = 0

    def lock(self):
        return contextlib.nullcontext()

    def is_running(self) -> bool:
        return self.running

    def sync(self) -> None:
        self.sync_calls += 1

    def close(self) -> None:
        self.close_calls += 1
        self.running = False


class ViewerRig(EntryRig):
    def setUp(self) -> None:
        super().setUp()
        self.vis = FakeViewer()
        self.launches = 0

    def launch(self, *a, **kw):
        self.launches += 1
        return self.vis

    def patches(self, ser: ServoSerial, extra=()):
        return [mock.patch.object(combined_sink, "ReadOnlyAgxNero", VirtualReadOnlyNero),
                mock.patch.object(hardware, "NERO_CONNECT_TIMEOUT", 0.5),
                mock.patch("mujoco.viewer.launch_passive", self.launch),
                mock.patch.object(combined_sink, "_frame_robot", lambda *a: None),
                mock.patch.object(combined_sink, "_place_viewer_right", lambda *a: None),
                mock.patch("mujoco.mjv_addGeoms", lambda *a: None),
                *self.orca_spy(ser), *extra]

    def argv(self, hz: float = 2.0) -> list[str]:
        # 2 Hz main loop: the viewer thread's idle refresh (> 0.15 s without a step) runs in between
        return ["--nero-can", self.channel, "--orca-model-path", self.hand, "--print-hz", str(hz)]

    def assert_closed_once(self, ser: ServoSerial, viewer_opened: bool = True) -> None:
        nero = VirtualReadOnlyNero.instances[0]
        self.assertEqual(self.vis.close_calls, 1 if viewer_opened else 0)
        self.assertEqual(self.launches, 1 if viewer_opened else 0)
        self.assertEqual(nero.close_calls, 1)
        self.assertIsNone(nero._robot)
        self.assertEqual(ser.close_calls, 1)
        self.assertFalse(ser.is_open)
        self.assertTrue(ser.instructions() <= {2})  # READ only
        self.assert_bus_silent()

    def run_bounded(self, fn, argv, patches, timeout: float = 20.0):
        """Run main() in this thread with a watchdog that closes the fake window if it hangs."""
        timer = threading.Timer(timeout, lambda: setattr(self.vis, "running", False))
        timer.start()
        try:
            return self.run_main(fn, argv, patches)
        finally:
            timer.cancel()


class IdleRefreshExceptionTest(ViewerRig):
    def test_viewer_thread_exception_stops_frames_reports_and_closes_once(self) -> None:
        self.feed()
        ser = ServoSerial()
        real_read = ReadOnlyOrcaHand.read_deg
        state = {"sync_at_error": None}

        def read_deg(dev):
            if threading.current_thread().name == "mujoco-viewer" and state["sync_at_error"] is None:
                state["sync_at_error"] = self.vis.sync_calls
                raise OSError("serial read failed in the idle refresh")
            return real_read(dev)

        with self.assertRaises(mirror_real.MirrorViewerError) as cm:
            self.run_bounded(mirror_real.main, self.argv(),
                             self.patches(ser, [mock.patch.object(ReadOnlyOrcaHand, "read_deg", read_deg)]))
        self.assertIsNotNone(state["sync_at_error"], "the idle refresh never ran in the viewer thread")
        self.assertEqual(self.vis.sync_calls, state["sync_at_error"])  # no frame after the exception
        self.assertIsInstance(cm.exception.__cause__, OSError)
        self.assertIn("idle refresh", str(cm.exception))
        self.assert_closed_once(ser)


class NormalAndInvalidExitTest(ViewerRig):
    def test_user_closes_the_window(self) -> None:
        self.feed()
        ser = ServoSerial()

        def close_soon():
            deadline = time.monotonic() + 10
            while self.vis.sync_calls < 5 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.vis.running = False  # the user closes the window

        threading.Thread(target=close_soon, daemon=True).start()
        out = self.run_bounded(mirror_real.main, self.argv(hz=20), self.patches(ser))
        self.assertIn("orca:", out)
        self.assertGreaterEqual(self.vis.sync_calls, 5)
        self.assert_closed_once(ser)

    def test_invalid_first_reading(self) -> None:
        self.feed()
        ser = ServoSerial(raws={4: 480})
        with self.assertRaises(mirror_real.OrcaReadbackInvalid):
            self.run_bounded(mirror_real.main, self.argv(), self.patches(ser))
        self.assertEqual(self.vis.sync_calls, 0)
        self.assert_closed_once(ser, viewer_opened=False)

    def test_invalid_reading_while_mirroring(self) -> None:
        for where in ("main", "mujoco-viewer"):
            VirtualReadOnlyNero.instances = []
            self.vis, self.launches = FakeViewer(), 0
            self.feed()
            ser = ServoSerial()
            real_read = ReadOnlyOrcaHand.read_deg
            state = {"n": 0, "sync_at_error": None}

            def read_deg(dev, where=where):
                state["n"] += 1
                name = threading.current_thread().name
                if state["n"] >= 2 and state["sync_at_error"] is None and \
                        (name == where or (where == "main" and name == "MainThread")):
                    state["sync_at_error"] = self.vis.sync_calls
                    ser.silent = {5}
                return real_read(dev)

            with self.subTest(where=where):
                with self.assertRaises(mirror_real.OrcaReadbackInvalid) as cm:
                    self.run_bounded(mirror_real.main, self.argv(hz=2 if where != "main" else 20),
                                     self.patches(ser, [mock.patch.object(ReadOnlyOrcaHand, "read_deg", read_deg)]))
                self.assertIn("while mirroring", str(cm.exception.code))
                self.assertIsNotNone(state["sync_at_error"])
                self.assertLessEqual(self.vis.sync_calls - state["sync_at_error"], 1)  # at most the frame in flight
                self.assert_closed_once(ser)


class RealFollowViewerErrorTest(ViewerRig):
    """H2-ORCA-READBACK-RACE-01: ``tracker.real_follow.main`` (shadow/shadow, viewer on) when the
    viewer thread's idle refresh fails: no frame, no dispatch after the error, main() reports it,
    closes viewer / CAN / serial port once each and saves the log. READ only, no CAN frame."""

    def test_viewer_error_stops_the_loop_closes_and_saves_the_log(self) -> None:
        from tests.h0_fakes import StubVut
        from tracker import real_follow as rf

        self.feed()
        ser = ServoSerial()
        real_read = ReadOnlyOrcaHand.read_deg
        real_dispatch = combined_sink.CombinedNeroOrcaSink.dispatch_action
        t_start = time.monotonic()
        state = {"sync_at_error": None, "viewer_reads": 0, "main_reads_after": 0, "dispatch": 0,
                 "dispatch_after": 0, "sink": None}

        def read_deg(dev):
            name = threading.current_thread().name
            sink = state["sink"]
            if name == "mujoco-viewer":
                state["viewer_reads"] += 1
                if state["sync_at_error"] is None and state["viewer_reads"] >= 5:
                    state["sync_at_error"] = self.vis.sync_calls
                    raise OSError("serial read failed in the idle refresh")
            elif sink is not None and sink.viewer_error is not None:
                state["main_reads_after"] += 1
            return real_read(dev)

        def dispatch(sink, action):
            state["sink"] = sink
            state["dispatch"] += 1
            if sink.viewer_error is not None:
                state["dispatch_after"] += 1
            return real_dispatch(sink, action)

        log = Path(tempfile.mkdtemp(prefix="rf_viewer_err_")) / "run.npz"
        self.addCleanup(shutil.rmtree, log.parent, True)
        argv = self.rf_argv(path=self.hand, seconds=15)
        argv.remove("--no-viewer")
        argv += ["--log", str(log)]
        patches = self.patches(ser, [
            mock.patch.object(rf, "VutClient", StubVut),
            mock.patch.object(combined_sink, "IDLE_REFRESH_S", -1.0),  # the viewer refreshes every frame
            mock.patch.object(ReadOnlyOrcaHand, "read_deg", read_deg),
            mock.patch.object(combined_sink.CombinedNeroOrcaSink, "dispatch_action", dispatch)])
        out = self.run_bounded(rf.main, argv, patches)
        elapsed = time.monotonic() - t_start
        self.assertIsNotNone(state["sync_at_error"], "the viewer never failed")
        self.assertGreaterEqual(state["viewer_reads"], 5)  # concurrent viewer + control reads before it
        self.assertGreater(state["dispatch"], 0)
        self.assertEqual(state["dispatch_after"], 0)  # nothing computed or dispatched after it
        self.assertLessEqual(state["main_reads_after"], 1)  # at most the read of the tick in flight
        self.assertEqual(self.vis.sync_calls, state["sync_at_error"])  # no frame after it
        self.assertLess(elapsed, 10.0)  # stopped by the error, not by --seconds
        self.assertIn("stopped by OSError('serial read failed in the idle refresh')", out)
        self.assertIn(f"log -> {log}", out)
        with np.load(log, allow_pickle=False) as z:
            self.assertGreater(len(z["t"]), 0)
        self.assert_closed_once(ser)


class H1RawRecordPathTest(unittest.TestCase):
    """What the existing H1 read / diagnostic path records per motor (no new recording feature)."""

    def make(self, ser: ServoSerial) -> ReadOnlyOrcaHand:
        with mock.patch.object(ReadOnlyOrcaHand, "_open_port", servo_port(ser)):
            dev = ReadOnlyOrcaHand(hand_config_path())
            dev.connect()
        self.addCleanup(dev.close)
        return dev

    # mixed reading: valid axes, out-of-range (incl. the 4-axis H1 pattern), a sign-bit register, a dead axis
    RAWS = {4: register(5.513), 5: register(5.551), 6: register(5.536), 13: register(0.756),
            2: 0x8000 | 130, 3: 480}
    SILENT = {9}

    def test_what_the_existing_path_records(self) -> None:
        ser = ServoSerial(raws=dict(self.RAWS), silent=self.SILENT)
        dev = self.make(ser)
        deg = dev.read_deg()
        issues = dev.readback_issues
        cfg = dev.config
        self.assertEqual(len(cfg.motor_ids), 17)
        self.assertEqual(set(deg), set(cfg.joint_ids))  # 17-axis coverage of the joint values
        invalid = {cfg.motor_to_joint_dict[m] for m in (2, 3, 4, 5, 6, 9, 13)}
        self.assertEqual(set(issues), invalid)
        for joint in invalid:  # invalid axes: id, raw tick (signed), SDK wrap and correction kept apart
            info = issues[joint]
            m = info["motor_id"]
            self.assertEqual(cfg.motor_to_joint_dict[m], joint)
            self.assertTrue(math.isnan(deg[joint]))
            if m in self.SILENT:
                self.assertEqual((info["kind"], info["raw_ticks"]), ("comm", None))
                self.assertTrue(math.isnan(info["raw_rad"]))
                continue
            reg = self.RAWS[m]
            ticks = -(reg & 0x7FFF) if reg & 0x8000 else reg  # scs_tohost(reg, 15)
            self.assertAlmostEqual(info["raw_ticks"], ticks, places=6)  # float, rad * 4096/2pi
            self.assertAlmostEqual(info["raw_rad"], ticks * 2 * np.pi / 4096, places=12)
            self.assertAlmostEqual(info["corrected_rad"], info["raw_rad"] - info["wrap_rad"], places=12)
            self.assertEqual(info["kind"], "range")
        self.assertLess(issues[cfg.motor_to_joint_dict[2]]["raw_ticks"], 0)  # sign bit kept
        valid = set(cfg.joint_ids) - invalid
        self.assertEqual(len(valid), 10)
        for joint in valid:  # valid axes: only the SDK-converted joint angle, no raw tick anywhere
            self.assertTrue(math.isfinite(deg[joint]))
            self.assertNotIn(joint, issues)
        # no read timestamp / sample id on the reading or its diagnostics
        self.assertFalse(any(k in info for info in issues.values() for k in ("t", "time", "timestamp", "sample")))
        self.assertFalse(any(hasattr(dev, a) for a in ("last_read_time", "raw_ticks", "last_raw")))

    def test_mirror_output_carries_raw_ticks_only_for_invalid_axes(self) -> None:
        ser = ServoSerial(raws={4: 480})
        dev = self.make(ser)
        dev.read_deg()
        with self.assertLogs(hardware.logger, "WARNING") as logs:
            dev._reported = None
            dev.read_deg()
        text = "\n".join(logs.output)
        self.assertIn("motor 4 / index_abd: raw", text)
        self.assertIn("(480 ticks)", text)
        self.assertEqual(text.count("Orca readback motor"), 1)  # the 16 valid axes are not in the log
        self.assertNotRegex(text, r"\d\d:\d\d:\d\d")  # no time in the record (mirror logs '%(message)s')


if __name__ == "__main__":
    unittest.main()
