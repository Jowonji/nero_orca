"""Fakes at the SDK boundary for the H0 / H1 integration tests (no hardware, no device sockets).

- ``hand_config_path()``: a temporary copy of the repository's real-hand config (Feetech, calibrated);
  the tracked files and the installed SDK models are never touched.
- ``ServoSerial``: a serial port with Feetech servos behind it: answers present-position READs,
  records every byte written. ``silent`` ids (or ``silent_all``) do not answer (read → timeout → NaN).
- ``NeroFeeder``: publishes Nero joint feedback frames (0x2A5/6/7/9) on a python-can ``virtual`` channel.
- ``BusRecorder``: a second listener on the same virtual channel, keeps every frame.
- ``StubVut``: tracker client with no poses.
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
import threading
from pathlib import Path

import numpy as np

from hardware import ReadOnlyAgxNero, real_from_model

NERO_FEEDBACK_IDS = frozenset({0x2A5, 0x2A6, 0x2A7, 0x2A9})
FEETECH_READ = 2
PRESENT_POSITION_L = 56

_TMP: str | None = None


def hand_config_path() -> str:
    global _TMP
    if _TMP is None:
        _TMP = tempfile.mkdtemp(prefix="h0_hand_")
        atexit.register(cleanup_hand_config)  # explicit removal, no implicit-cleanup ResourceWarning at exit
        shutil.copytree(Path(__file__).resolve().parents[1] / "config" / "orcahand_right", Path(_TMP) / "hand")
    return str(Path(_TMP) / "hand" / "config.yaml")


def cleanup_hand_config() -> None:
    """Remove the temporary hand config copy; the next ``hand_config_path()`` recreates it."""
    global _TMP
    if _TMP is not None:
        shutil.rmtree(_TMP, ignore_errors=True)
        _TMP = None


def calibrated_mid_ticks() -> dict[int, int]:
    """Per-motor present-position register value at the middle of the repository hand's calibrated
    motor range (read-only), i.e. a reading the SDK converts to a valid joint angle."""
    import yaml

    calib = Path(__file__).resolve().parents[1] / "config" / "orcahand_right" / "calibration.yaml"
    limits = yaml.safe_load(calib.read_text())["motor_limits"]
    return {int(m): int(round((lo + hi) / 2 * 4096 / (2 * np.pi))) for m, (lo, hi) in limits.items()}


def register(rad: float) -> int:
    """Feetech present-position register for ``rad``: 4096 ticks/turn, bit 15 = sign (``scs_tohost(…, 15)``)."""
    ticks = int(round(rad * 4096 / (2 * np.pi)))
    return ticks if ticks >= 0 else 0x8000 | -ticks


class ServoSerial:
    """``raw``: one register value for every servo (legacy); default: each motor at the middle of its
    calibrated range. ``raws``: per-id register values on top."""

    def __init__(self, raw: int | None = None, silent=(), raws: dict[int, int] | None = None) -> None:
        self.written: list[bytes] = []
        self.is_open = True
        self.raw = None if raw is None else int(raw)
        self.raws = calibrated_mid_ticks() if raw is None else {}
        self.raws.update(raws or {})
        self.silent = set(silent)
        self.silent_all = False
        self.close_calls = 0
        self._rx = bytearray()

    @property
    def in_waiting(self) -> int:
        return len(self._rx)

    def write(self, data) -> int:
        pkt = bytes(data)
        self.written.append(pkt)
        if (len(pkt) >= 8 and pkt[4] == FEETECH_READ and pkt[5] == PRESENT_POSITION_L
                and not self.silent_all and pkt[2] not in self.silent):
            value = self.raws.get(pkt[2], self.raw if self.raw is not None else 2048)
            body = [pkt[2], 4, 0, value & 0xFF, (value >> 8) & 0xFF]
            self._rx += bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF])
        return len(pkt)

    def read(self, n) -> bytes:
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.close_calls += 1
        self.is_open = False

    def instructions(self) -> set[int]:
        return {p[4] for p in self.written}


def servo_port(ser: ServoSerial, open_ok: bool = True):
    """A replacement for ``ReadOnlyOrcaHand._open_port`` that attaches ``ser``."""

    def open_port(self_dev, port_handler) -> bool:
        if not open_ok:
            return False
        port_handler.ser = ser
        port_handler.is_open = True
        port_handler.tx_time_per_byte = 1e-5
        return True

    return open_port


class NeroFeeder:
    def __init__(self, channel: str, q_model, period: float = 0.01) -> None:
        import can

        self._bus = can.Bus(interface="virtual", channel=channel, receive_own_messages=False)
        self.q_model = np.asarray(q_model, dtype=np.float64)
        self._period = period
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="nero-feeder", daemon=True)

    def _frames(self):
        import can

        mdeg = [int(round(v)) for v in np.degrees(real_from_model(self.q_model)) * 1000.0]
        words = mdeg + [0]
        for i, fid in enumerate((0x2A5, 0x2A6, 0x2A7, 0x2A9)):
            data = words[2 * i].to_bytes(4, "big", signed=True) + words[2 * i + 1].to_bytes(4, "big", signed=True)
            yield can.Message(arbitration_id=fid, data=data, is_extended_id=False)

    def _run(self) -> None:
        while not self._stop.wait(self._period):
            for msg in self._frames():
                self._bus.send(msg)

    def start(self) -> "NeroFeeder":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._bus.shutdown()


class BusRecorder:
    def __init__(self, channel: str) -> None:
        import can

        self._bus = can.Bus(interface="virtual", channel=channel, receive_own_messages=False)
        self.ids: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="bus-recorder", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            msg = self._bus.recv(timeout=0.05)
            if msg is not None:
                self.ids.append(msg.arbitration_id)

    def foreign(self) -> list[int]:
        """Frames that are not the fake arm's own feedback: anything our process transmitted."""
        return [i for i in self.ids if i not in NERO_FEEDBACK_IDS]

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._bus.shutdown()


class VirtualReadOnlyNero(ReadOnlyAgxNero):
    """The read-only Nero on a virtual channel; instances and close calls are recorded."""

    instances: list["VirtualReadOnlyNero"] = []

    def __init__(self, channel: str = "can0", interface: str = "virtual") -> None:
        super().__init__(channel=channel, interface="virtual")
        self.connected = False
        self.closed = False
        self.close_calls = 0
        VirtualReadOnlyNero.instances.append(self)

    def connect(self) -> None:
        self.connected = True
        super().connect()

    def close(self) -> None:
        self.closed = True
        self.close_calls += 1
        super().close()


class StubVut:
    """``tracker.vut_client.VutClient`` stand-in: connected to nothing, never a pose."""

    def __init__(self, *a, **kw) -> None:
        pass

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def latest_valid(self, **kw):
        return None

    def latest(self, **kw):
        return None
