"""SDK-boundary checks of the read-only (H1/H2 shadow) drivers: nothing but reads leaves the process.

Nero: the real pyAgxArm driver on an in-process python-can ``virtual`` bus, with a second listener on
the same channel. Orca: the real orca_core Feetech client / packet handler on a fake serial port that
records every byte. No hardware, no sockets to devices."""

from __future__ import annotations

import gc
import math
import threading
import unittest
from unittest import mock

import numpy as np

import hardware
from hardware import ReadOnlyAgxNero, ReadOnlyOrcaHand, ReadOnlyViolation, lock_can_writes
from tests.h0_fakes import ServoSerial, hand_config_path, servo_port


class NeroReadOnlyTest(unittest.TestCase):
    def setUp(self) -> None:
        import can

        self.channel = f"ro_nero_{id(self)}"
        self.listener = can.Bus(interface="virtual", channel=self.channel, receive_own_messages=False)
        self.addCleanup(self.listener.shutdown)

    def assert_bus_silent(self) -> None:
        self.assertIsNone(self.listener.recv(timeout=0.2), "a CAN frame reached the bus")

    def test_sdk_write_calls_send_nothing(self) -> None:
        dev = ReadOnlyAgxNero(channel=self.channel, interface="virtual")
        robot = dev._create_robot()
        lock_can_writes(robot)
        robot.connect()
        lock_can_writes(robot)
        self.addCleanup(robot.disconnect)
        calls = (lambda: robot.enable(), lambda: robot.disable(), lambda: robot.set_speed_percent(10),
                 lambda: robot.set_motion_mode(robot.OPTIONS.MOTION_MODE.J), lambda: robot.move_j([0.0] * 7))
        for call in calls:
            with self.assertRaises(Exception) as cm:
                call()
            self.assertIsInstance(cm.exception.__cause__ or cm.exception, ReadOnlyViolation)
        import can

        with self.assertRaises(ReadOnlyViolation):  # the bus itself is locked too
            robot._ctx.get_comm().send_bus.send(can.Message(arbitration_id=0x1, data=[0]))
        self.assert_bus_silent()

    def test_connect_without_feedback_fails_silently_on_bus(self) -> None:
        dev = ReadOnlyAgxNero(channel=self.channel, interface="virtual")
        with mock.patch.object(hardware, "NERO_CONNECT_TIMEOUT", 0.3):
            with self.assertRaisesRegex(RuntimeError, "no Nero joint feedback"):
                dev.connect()  # partial connect: comm open, no feedback
        with self.assertRaises(ReadOnlyViolation):
            dev.enable(10)
        with self.assertRaises(ReadOnlyViolation):
            dev.send_q(np.zeros(7))
        dev.close()
        self.assert_bus_silent()


class FakeSerial:
    """Records written bytes; reads time out (no servo answers)."""

    def __init__(self) -> None:
        self.written: list[bytes] = []
        self.is_open = True
        self.in_waiting = 0

    def write(self, data) -> int:
        self.written.append(bytes(data))
        return len(data)

    def read(self, n) -> bytes:
        return b""

    def reset_input_buffer(self) -> None:
        pass

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False


_TMP = None


def orca_config_path() -> str:
    """A temporary copy of the repository's real-hand config (Feetech, calibrated): tests never
    touch the tracked files or the installed SDK's models."""
    global _TMP
    import shutil
    import tempfile
    from pathlib import Path

    if _TMP is None:
        _TMP = tempfile.TemporaryDirectory(prefix="orca_ro_")
        shutil.copytree(Path(__file__).resolve().parents[1] / "config" / "orcahand_right", Path(_TMP.name) / "hand")
    return str(Path(_TMP.name) / "hand" / "config.yaml")


def tearDownModule() -> None:
    if _TMP is not None:
        _TMP.cleanup()


class OrcaReadOnlyTest(unittest.TestCase):
    def make(self, open_ok: bool = True) -> tuple[ReadOnlyOrcaHand, FakeSerial]:
        ser = FakeSerial()

        def open_port(self_dev, port_handler):
            port_handler.ser = ser
            port_handler.is_open = True
            port_handler.tx_time_per_byte = 1e-5
            return open_ok

        with mock.patch.object(ReadOnlyOrcaHand, "_open_port", open_port):
            dev = ReadOnlyOrcaHand(orca_config_path())
            if open_ok:
                dev.connect()
        return dev, ser

    def instructions(self, ser: FakeSerial) -> set[int]:
        return {pkt[4] for pkt in ser.written}

    def test_connect_read_close_send_only_reads(self) -> None:
        from orca_core.hardware.feetech_client import FeetechClient

        dev, ser = self.make()
        self.assertEqual(ser.written, [])  # connect wrote nothing (no mode, no torque)
        self.assertNotIn(dev._client, FeetechClient.OPEN_CLIENTS)  # no atexit torque-off
        deg = dev.read_deg()
        self.assertTrue(ser.written)
        self.assertEqual(self.instructions(ser), {2})  # READ only
        self.assertTrue(all(not np.isfinite(v) for v in deg.values()))  # failed reads are NaN, not 0
        dev.close()
        n = len(ser.written)
        dev._hand.disconnect()  # what OrcaHand.__del__ does
        del dev
        gc.collect()
        self.assertEqual(len(ser.written), n)
        self.assertFalse(ser.is_open)

    def test_every_sdk_write_path_is_refused(self) -> None:
        dev, ser = self.make()
        hand, client = dev._hand, dev._client
        ids = list(client.motor_ids)
        attempts = (
            lambda: hand.enable_torque(), lambda: hand.disable_torque(),  # client detached: no bus access
            lambda: client.set_torque_enabled(ids, True, retries=0),
            lambda: client.set_torque_enabled(ids, False, retries=0),
            # (client.set_operating_mode is left out: on a refused write it retries a torque write
            #  forever inside the SDK; nothing in the read-only path calls it.)
            lambda: client.write_desired_pos(ids, np.zeros(len(ids))),
            lambda: client.write_desired_current(ids, np.zeros(len(ids))),
            lambda: client.packet_handler.write1ByteTxRx(ids[0], 33, 0),  # FeetechClient.connect's mode write
            lambda: client.calibrate_offset(ids[0]),
            lambda: hand.set_joint_positions({"index_mcp": 10.0}),
            lambda: dev.enable(), lambda: dev.send_deg({"index_mcp": 10.0}),
        )
        for attempt in attempts:
            try:
                attempt()
            except Exception:
                pass  # refused (ReadOnlyViolation) or the SDK's own error handling
        self.assertFalse(any(pkt[4] not in hardware.FEETECH_READ_INSTRUCTIONS for pkt in ser.written),
                         f"write packet left the port: {[p.hex() for p in ser.written]}")
        with self.assertRaises(ReadOnlyViolation):
            client.port_handler.writePort(bytes([0xFF, 0xFF, 1, 4, 3, 40, 1, 0]))  # raw WRITE
        dev.close()

    def test_partial_connect_failure_writes_nothing(self) -> None:
        dev, ser = self.make(open_ok=False)
        with mock.patch.object(ReadOnlyOrcaHand, "_open_port", return_value=False):
            with self.assertRaises(OSError):
                dev.connect()
        dev.close()
        dev._hand.disconnect()
        self.assertEqual(ser.written, [])

    def test_incomplete_calibration_refused_without_yaml_write(self) -> None:
        from orca_core import hardware_hand

        bad = mock.Mock(motor_limits_dict={1: [None, 1.0]})
        with mock.patch("orca_core.calibration.CalibrationResult.from_calibration_path", return_value=bad), \
                mock.patch.object(hardware_hand, "update_yaml") as upd:
            with self.assertRaisesRegex(ReadOnlyViolation, "calibration incomplete"):
                ReadOnlyOrcaHand(orca_config_path())
        upd.assert_not_called()

    def test_constructor_config_write_is_refused(self) -> None:
        from orca_core import hardware_hand

        def sanity(self_hand):
            hardware_hand.update_yaml(self_hand.config.calibration_path, "calibrated", False)

        with mock.patch.object(hardware_hand.OrcaHand, "_sanity_check", sanity), \
                mock.patch("orca_core.utils.utils.yaml.dump") as dump:
            with self.assertRaises(ReadOnlyViolation):
                ReadOnlyOrcaHand(orca_config_path())
        dump.assert_not_called()


class GateSerial(ServoSerial):
    """Pauses thread ``reader-A`` right after its first reading's last position READ (the response is
    already queued) until ``release`` is set: the second reader then runs against that exact state."""

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.paused = threading.Event()
        self.release = threading.Event()

    def write(self, data) -> int:
        n = super().write(data)
        pkt = bytes(data)
        if (threading.current_thread().name == "reader-A" and not self.paused.is_set()
                and len(pkt) >= 6 and pkt[4] == 2 and pkt[2] == 17):
            self.paused.set()
            self.release.wait(5.0)
        return n


class SignalLock:
    """Lock wrapper: sets ``contended`` when an acquire would block. A thread named ``hold`` then
    waits for ``until`` before acquiring (the SDK client is used only after that point)."""

    def __init__(self, inner, contended: threading.Event, hold: str | None = None,
                 until: threading.Event | None = None) -> None:
        self._inner, self.contended, self._hold, self._until = inner, contended, hold, until

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if self._inner.acquire(False):
            return True
        self.contended.set()
        if not blocking:
            return False
        if self._until is not None and threading.current_thread().name == self._hold:
            self._until.wait(5.0)
        return self._inner.acquire(True, timeout)

    def release(self) -> None:
        self._inner.release()

    __enter__ = acquire

    def __exit__(self, *exc) -> None:
        self.release()


class NoLock:
    """The driver lock removed: the pre-fix behaviour."""

    def __enter__(self) -> None:
        pass

    def __exit__(self, *exc) -> None:
        pass


class OrcaConcurrentReadTest(unittest.TestCase):
    """H2-ORCA-READBACK-RACE-01: control loop and viewer idle refresh read the same read-only hand.

    Fixed schedule, no timing luck: reader A pauses inside its first reading (client attached, SDK
    motor lock held); reader B starts and blocks on whichever lock it reaches first (SignalLock tells
    which); B may use the SDK client only after A has returned. Without the driver lock that is the
    H2 error (_motor_client None); with it B waits for A and both readings are complete."""

    def make(self, ser: ServoSerial) -> ReadOnlyOrcaHand:
        with mock.patch.object(ReadOnlyOrcaHand, "_open_port", servo_port(ser)):
            dev = ReadOnlyOrcaHand(hand_config_path())
            dev.connect()
        self.addCleanup(dev.close)
        return dev

    def race(self, dev: ReadOnlyOrcaHand, ser: GateSerial, second="read"):
        """Reader A, then ``second`` (``read`` or ``close``) while A is inside its reading. Returns
        (results, errors, driver lock contended, SDK motor lock contended)."""
        a_done, io_hit, sdk_hit, any_hit = (threading.Event() for _ in range(4))
        if not isinstance(dev._io_lock, NoLock):
            dev._io_lock = SignalLock(dev._io_lock, io_hit)
        dev._hand._motor_lock = SignalLock(dev._hand._motor_lock, sdk_hit, hold="reader-B", until=a_done)
        for ev in (io_hit, sdk_hit):  # either contention = B is blocked
            ev.set = (lambda orig: lambda: (orig(), any_hit.set()))(ev.set)
        results, errors = {}, {}

        def body(name, fn, done=None):
            def run():
                try:
                    results[name] = fn()
                except Exception as exc:  # noqa: BLE001 - the test inspects it
                    errors[name] = exc
                finally:
                    if done is not None:
                        done.set()
            return threading.Thread(target=run, name=name, daemon=True)

        a = body("reader-A", dev.read_deg, a_done)
        b = body("reader-B", dev.read_deg if second == "read" else dev.close)
        a.start()
        self.assertTrue(ser.paused.wait(5.0), "reader A never reached its reading")
        b.start()
        self.assertTrue(any_hit.wait(5.0), "reader B never blocked")
        closed_while_reading = ser.close_calls
        ser.raws[3] += 7  # B's own reading differs from A's on motor 3
        ser.release.set()
        a.join(5.0)
        b.join(5.0)
        self.assertFalse(a.is_alive() or b.is_alive())
        return results, errors, io_hit.is_set(), sdk_hit.is_set(), closed_while_reading

    def by_motor(self, sample: dict) -> dict[int, dict]:
        return {m["motor_id"]: m for m in sample["motors"]}

    def test_without_the_lock_the_schedule_reproduces_the_h2_error(self) -> None:
        ser = GateSerial()
        dev = self.make(ser)
        dev._io_lock = NoLock()
        results, errors, _, sdk_hit, _ = self.race(dev, ser)
        self.assertTrue(sdk_hit)  # B reached the SDK while A held it
        self.assertIn("reader-A", results)
        self.assertIsInstance(errors.get("reader-B"), AttributeError)
        self.assertIn("NoneType", str(errors["reader-B"]))  # = the H2 shadow exception
        self.assertEqual(ser.instructions(), {2})

    def concurrent_reads(self, silent=()):
        ser = GateSerial(silent=silent)
        dev = self.make(ser)
        seen = []
        dev.on_sample = seen.append
        first3 = ser.raws[3]
        results, errors, io_hit, sdk_hit, _ = self.race(dev, ser)
        self.assertEqual(errors, {})
        self.assertTrue(io_hit)
        self.assertFalse(sdk_hit)  # B never touched the SDK client during A's reading
        a, b = results["reader-A"], results["reader-B"]
        self.assertEqual(len(a), 17)
        self.assertEqual(len(b), 17)
        # evidence in reading order, one sample per reading, each with its own bus reads and ticks
        self.assertEqual([s["seq"] for s in seen], [1, 2])
        self.assertIs(seen[-1], dev.last_sample)
        self.assertEqual([s["bus_reads"] for s in seen], [2, 1])  # A: + the SDK's first wrap READ
        self.assertLessEqual(seen[0]["t_mono_read"], seen[1]["t_mono_start"])
        self.assertEqual(self.by_motor(seen[0])[3]["tick"], first3)
        self.assertEqual(self.by_motor(seen[1])[3]["tick"], first3 + 7)
        for sample, deg in zip(seen, (a, b)):
            self.assertEqual(sorted(self.by_motor(sample)), list(range(1, 18)))
            for rec in sample["motors"]:
                pub = deg[rec["joint"]]
                if rec["valid"]:
                    self.assertEqual(rec["published_deg"], pub)
                else:
                    self.assertIsNone(rec["published_deg"])
                    self.assertTrue(math.isnan(pub))
        self.assertEqual(ser.instructions(), {2})  # READ only
        return dev, seen, a, b

    def test_concurrent_reads_are_serialized_17_valid_axes(self) -> None:
        dev, seen, a, b = self.concurrent_reads()
        self.assertTrue(all(s["valid"] for s in seen))
        self.assertTrue(all(math.isfinite(v) for v in (*a.values(), *b.values())))
        self.assertEqual(dev.readback_issues, {})

    def test_concurrent_invalid_reading_stays_per_axis(self) -> None:
        dev, seen, a, b = self.concurrent_reads(silent={9})
        joint9 = dev.config.motor_to_joint_dict[9]
        for sample, deg in zip(seen, (a, b)):
            self.assertFalse(sample["valid"])
            self.assertEqual([r["motor_id"] for r in sample["motors"] if not r["valid"]], [9])
            self.assertTrue(math.isnan(deg[joint9]))
            self.assertTrue(all(math.isfinite(v) for j, v in deg.items() if j != joint9))
        self.assertEqual(list(dev.readback_issues), [joint9])

    def test_close_waits_for_the_reading_then_closes_once(self) -> None:
        ser = GateSerial()
        dev = self.make(ser)
        results, errors, io_hit, sdk_hit, closed_while_reading = self.race(dev, ser, second="close")
        self.assertEqual(errors, {})
        self.assertTrue(io_hit)
        self.assertEqual(closed_while_reading, 0)  # the port stayed open under the reading
        self.assertTrue(all(math.isfinite(v) for v in results["reader-A"].values()))
        self.assertEqual((ser.close_calls, ser.is_open), (1, False))
        self.assertIsNone(dev._client)
        self.assertIsNone(dev._hand._motor_client)
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            dev.read_deg()
        dev.close()  # idempotent
        self.assertEqual(ser.close_calls, 1)
        self.assertEqual(ser.instructions(), {2})


class ShadowDefaultsTest(unittest.TestCase):
    def test_shadow_outputs_default_to_read_only_drivers(self) -> None:
        """mirror_real.py / real_follow shadow build the sink without devices: they get the read-only ones."""
        import combined_sink

        sink = combined_sink.CombinedNeroOrcaSink(nero_output="shadow", orca_output="shadow", show_viewer=False,
                                                  orca_model_path=orca_config_path())
        self.assertIsInstance(sink._nero._device, ReadOnlyAgxNero)
        self.assertIsInstance(sink._orca._device, ReadOnlyOrcaHand)
        with self.assertRaisesRegex(ReadOnlyViolation, "calibration incomplete"):  # SDK default model
            combined_sink.CombinedNeroOrcaSink(nero_output="sim", orca_output="shadow", show_viewer=False)
        legacy = combined_sink.CombinedNeroOrcaSink(nero_output="sim", orca_output="sim", show_viewer=False)
        self.assertIsNone(legacy._nero._device)


if __name__ == "__main__":
    unittest.main()
