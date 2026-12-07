"""SDK-boundary checks of the read-only (H1/H2 shadow) drivers: nothing but reads leaves the process.

Nero: the real pyAgxArm driver on an in-process python-can ``virtual`` bus, with a second listener on
the same channel. Orca: the real orca_core Feetech client / packet handler on a fake serial port that
records every byte. No hardware, no sockets to devices."""

from __future__ import annotations

import gc
import unittest
from unittest import mock

import numpy as np

import hardware
from hardware import ReadOnlyAgxNero, ReadOnlyOrcaHand, ReadOnlyViolation, lock_can_writes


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
