"""Pure-Python client for the VIVE Hub ``tracker_server`` SDK socket (no HTC binaries needed).

VIVE Hub for Linux (v1.0.3 beta) runs a ``tracker_server`` daemon that owns the USB dongle and
publishes poses on a Unix-domain socket (default ``/tmp/vut.sock``). HTC's C++ SDK
(``libvut_sdk.a``) is a thin client over it; this module speaks the same wire protocol directly:

- Socket: ``AF_UNIX`` / ``SOCK_SEQPACKET`` (the SDK calls ``socket(1, 0x80005, 0)``), one message
  per packet, little-endian packed structs, protocol version 1.
- Every message is ``MsgHeader`` (type u8, version u8, flags u16, request_id u32, payload_len u32)
  followed by ``payload_len`` bytes. Requests carry a request id that the response echoes;
  events (pose 0x30, status 0x31) use request id 0.
- Handshake: the client sends HELLO (client_version, mask, 32-byte name) with request id 0, the
  server answers HELLO_ACK (server_version, session_id, server_time_ns).

Verified on 2026-12-03 by running HTC's own ``vut_demo`` against a fake server built from these
layouts (it decoded the device list, stats, pose and status exactly), before the live check.

Pose data (``TrackerPose``) is forwarded verbatim from the tracker: position in metres and a unit
quaternion ``(qx, qy, qz, qw)`` in the HTC / SteamVR (OpenVR) right-handed frame (y up), relative
to the map built by VIVE Hub's tracker setup. ``timestamp_ns`` is the server's CLOCK_MONOTONIC,
the same clock as ``time.monotonic_ns()``, so ``recv_ns - timestamp_ns`` is the delivery latency.

Validity: poses keep flowing in degraded states, so the raw device state (as the server sends it)
is turned into a ``TrackingStatus`` by an explicit table (``interpret_state``), never by masking:

    raw 2 (READY)            -> POSE           position + orientation usable
    raw 4 (ROTATION_ONLY)    -> ROTATION_ONLY  orientation only (position is frozen by the tracker)
    raw 18 (0x10 | 2)        -> INVALID, or POSE only with ``accept_state18=True`` (diagnostics/sim)
    raw 20 (0x10 | 4)        -> INVALID
    anything else            -> INVALID

18/20 are not in ``vut::DeviceState``: the live server sent them on 2026-12-03. tracker_server's own
state machine splits the tracker's status byte into ``raw & 0x07`` (pose status) and ``raw & 0xF8``
(flags) and the SDK bridge forwards the unmasked byte, so 18/20 look like Running_good /
Rotation_only plus an undocumented flag 0x10. That reading is a hypothesis, hence the opt-in.

``VutClient.latest_valid`` applies the table plus a freshness limit, and the state map is cleared
on every disconnect so nothing is trusted after a reconnect until the server reports a valid state
again. ``valid_epoch`` increments on every transition into POSE (including the first after a
(re)connect): a consumer must re-anchor whenever the epoch changes or ``latest_valid`` returned
None since its last anchor, however short the interruption was.

    with VutClient() as cli:                  # background thread, auto-reconnect
        cli.wait_connected(2.0)
        pose = cli.latest_valid(max_age_s=0.1)   # None unless fresh and READY
"""

from __future__ import annotations

import dataclasses
import enum
import itertools
import logging
import math
import os
import socket
import struct
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_SOCKET = os.environ.get("VUT_SOCKET", "/tmp/vut.sock")
PROTOCOL_VERSION = 1
MAX_PACKET = 64 * 1024 + 64
NAME_LEN = 32
QUAT_NORM_TOL = 0.05  # |‖q‖ - 1| above this rejects the packet; below, q is renormalised
DEFAULT_MAX_AGE_S = 0.1  # pose older than this (by receive time) is not used for control

HEADER = struct.Struct("<BBHII")
HELLO = struct.Struct(f"<HHI{NAME_LEN}s")
HELLO_ACK = struct.Struct("<HHIQ")
DEVICE_INFO = struct.Struct(f"<II{NAME_LEN}s")
COUNT = struct.Struct("<I")
GET_STATE_REQ = struct.Struct("<I")
GET_STATE_RESP = struct.Struct(f"<III{NAME_LEN}sQ")
POSE_EVENT = struct.Struct(f"<IIQ3f4f3f3f{NAME_LEN}s")
STATUS_EVENT = struct.Struct("<IIIIQ")
SUBSCRIBE = struct.Struct("<I")
SERVER_STATS = struct.Struct("<IIQQQQQ")

SUB_POSE = 1 << 0
SUB_STATUS = 1 << 1
SUB_ALL = SUB_POSE | SUB_STATUS


class MsgType(enum.IntEnum):
    HELLO = 0x01
    HELLO_ACK = 0x02
    LIST_DEVICES = 0x10
    LIST_DEVICES_RESP = 0x11
    GET_DEVICE_STATE = 0x12
    DEVICE_STATE_RESP = 0x13
    EVT_POSE = 0x30
    EVT_STATUS = 0x31
    SUBSCRIBE = 0x40
    GET_STATS = 0x50
    STATS_RESP = 0x51


class DeviceState(enum.IntEnum):
    """``vut::DeviceState``; labels follow the VIVE Hub UI."""

    NOT_CONNECTED = 0
    LOADING = 1
    READY = 2
    LOST_TRACKING = 3
    ROTATION_ONLY = 4
    PREPARING = 5
    SYNCING = 6
    SETUP_REQUIRED = 7
    OFF = 8

    @property
    def label(self) -> str:
        return self.name.replace("_", " ").capitalize()


class TrackingStatus(enum.IntEnum):
    """What a raw state allows (``interpret_state``)."""

    INVALID = 0
    ROTATION_ONLY = 1
    POSE = 2


STATE18_FLAGGED_READY = 0x10 | DeviceState.READY  # observed live, meaning of 0x10 unknown
STATE20_FLAGGED_ROTATION_ONLY = 0x10 | DeviceState.ROTATION_ONLY


def interpret_state(raw: int | None, accept_state18: bool = False) -> TrackingStatus:
    """Explicit raw-state table; unknown or unconfirmed values are INVALID (no bit masking)."""
    if raw == DeviceState.READY:
        return TrackingStatus.POSE
    if raw == DeviceState.ROTATION_ONLY:
        return TrackingStatus.ROTATION_ONLY
    if raw == STATE18_FLAGGED_READY and accept_state18:
        return TrackingStatus.POSE
    return TrackingStatus.INVALID


def state_label(state: int | None) -> str:
    if state is None:
        return "Unknown"
    try:
        return DeviceState(state).label
    except ValueError:
        return f"State {state}"


class ProtocolError(ValueError):
    """A packet that does not follow the vut wire protocol."""


@dataclass(frozen=True)
class TrackerPose:
    device_id: int
    serial: str
    timestamp_ns: int  # server CLOCK_MONOTONIC
    recv_ns: int  # time.monotonic_ns() when this process read the packet
    position: np.ndarray  # (3,) m, OpenVR frame
    orientation: np.ndarray  # (4,) qx, qy, qz, qw (unit)
    velocity: np.ndarray  # (3,) m/s, 0 if unknown
    angular_velocity: np.ndarray  # (3,) rad/s, 0 if unknown
    flags: int
    state: int | None = None  # raw device state known when the pose arrived
    tracking: TrackingStatus = TrackingStatus.INVALID  # interpreted at arrival
    valid_epoch: int = 0  # device's valid_epoch at arrival (see module docstring)

    @property
    def latency_s(self) -> float:
        return (self.recv_ns - self.timestamp_ns) * 1e-9

    def age_s(self, now_ns: int | None = None) -> float:
        return ((time.monotonic_ns() if now_ns is None else now_ns) - self.recv_ns) * 1e-9


@dataclass(frozen=True)
class TrackerStatus:
    device_id: int
    state: int
    error_code: int
    timestamp_ns: int
    recv_ns: int


@dataclass(frozen=True)
class DeviceInfo:
    device_id: int
    state: int
    name: str


@dataclass(frozen=True)
class ServerStats:
    session_count: int
    device_count: int
    sessions_accepted_total: int
    events_sent_total: int
    events_dropped_total: int
    uptime_ns: int
    server_time_ns: int


# --------------------------------------------------------------------------- codec


def _cstr(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", errors="replace")


def encode_message(msg_type: int, payload: bytes = b"", request_id: int = 0) -> bytes:
    return HEADER.pack(int(msg_type), PROTOCOL_VERSION, 0, request_id, len(payload)) + payload


def encode_hello(client_name: str, subscribe_mask: int = SUB_ALL) -> bytes:
    name = client_name.encode("utf-8")[: NAME_LEN - 1]  # keep the NUL terminator
    return encode_message(MsgType.HELLO, HELLO.pack(PROTOCOL_VERSION, 0, subscribe_mask, name))


def decode_message(data: bytes) -> tuple[int, int, bytes]:
    """Split one packet into (type, request_id, payload); raise ``ProtocolError`` if malformed."""
    if len(data) < HEADER.size:
        raise ProtocolError(f"packet of {len(data)} bytes is shorter than the header")
    msg_type, version, _flags, request_id, payload_len = HEADER.unpack_from(data)
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"protocol version {version}, expected {PROTOCOL_VERSION}")
    if payload_len != len(data) - HEADER.size:
        raise ProtocolError(
            f"payload_len {payload_len} but {len(data) - HEADER.size} payload bytes received"
        )
    return msg_type, request_id, bytes(data[HEADER.size :])


def _expect_size(payload: bytes, layout: struct.Struct, what: str) -> None:
    if len(payload) != layout.size:
        raise ProtocolError(f"{what} payload is {len(payload)} bytes, expected {layout.size}")


def decode_pose(payload: bytes, recv_ns: int, state: int | None = None) -> TrackerPose:
    _expect_size(payload, POSE_EVENT, "pose")
    v = POSE_EVENT.unpack(payload)
    device_id, flags, ts = v[0], v[1], v[2]
    pos = np.array(v[3:6], dtype=np.float64)
    quat = np.array(v[6:10], dtype=np.float64)
    vel = np.array(v[10:13], dtype=np.float64)
    ang = np.array(v[13:16], dtype=np.float64)
    if device_id == 0:
        raise ProtocolError("pose for reserved device id 0")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(quat))):
        raise ProtocolError(f"non-finite pose from device {device_id}")
    norm = float(np.linalg.norm(quat))
    if abs(norm - 1.0) > QUAT_NORM_TOL:
        raise ProtocolError(f"quaternion norm {norm:.3f} from device {device_id}")
    vel = np.where(np.isfinite(vel), vel, 0.0)
    ang = np.where(np.isfinite(ang), ang, 0.0)
    return TrackerPose(
        device_id=device_id,
        serial=_cstr(v[16]),
        timestamp_ns=ts,
        recv_ns=recv_ns,
        position=pos,
        orientation=quat / norm,
        velocity=vel,
        angular_velocity=ang,
        flags=flags,
        state=state,
    )


def decode_status(payload: bytes, recv_ns: int) -> TrackerStatus:
    _expect_size(payload, STATUS_EVENT, "status")
    device_id, state, error_code, _reserved, ts = STATUS_EVENT.unpack(payload)
    return TrackerStatus(device_id, state, error_code, ts, recv_ns)


def decode_device_list(payload: bytes) -> list[DeviceInfo]:
    if len(payload) < COUNT.size:
        raise ProtocolError("device list without a count")
    (count,) = COUNT.unpack_from(payload)
    if len(payload) != COUNT.size + count * DEVICE_INFO.size:
        raise ProtocolError(f"device list of {count} entries has {len(payload)} bytes")
    return [
        DeviceInfo(dev, state, _cstr(name))
        for dev, state, name in DEVICE_INFO.iter_unpack(payload[COUNT.size :])
    ]


def decode_device_state(payload: bytes) -> tuple[DeviceInfo, int] | None:
    _expect_size(payload, GET_STATE_RESP, "device state")
    found, dev, state, name, ts = GET_STATE_RESP.unpack(payload)
    return (DeviceInfo(dev, state, _cstr(name)), ts) if found else None


def decode_hello_ack(payload: bytes) -> tuple[int, int, int]:
    _expect_size(payload, HELLO_ACK, "hello ack")
    server_version, _reserved, session_id, server_time_ns = HELLO_ACK.unpack(payload)
    return server_version, session_id, server_time_ns


def decode_stats(payload: bytes) -> ServerStats:
    _expect_size(payload, SERVER_STATS, "server stats")
    return ServerStats(*SERVER_STATS.unpack(payload))


# --------------------------------------------------------------------------- client

PoseListener = Callable[[TrackerPose], None]
StatusListener = Callable[[TrackerStatus], None]
ConnectionListener = Callable[[bool], None]


class VutClient:
    """Background reader of the tracker_server socket with per-device latest pose and state.

    Listeners run on the reader thread: copy what you need and return quickly.
    """

    def __init__(
        self,
        socket_path: str = DEFAULT_SOCKET,
        client_name: str = "nero_orca",
        subscribe_mask: int = SUB_ALL,
        auto_reconnect: bool = True,
        connect_timeout_s: float = 1.0,
        backoff_s: tuple[float, float] = (0.2, 2.0),
        poll_s: float = 0.2,
        accept_state18: bool = False,
    ) -> None:
        """``accept_state18`` treats raw state 18 as POSE. It rests on an unconfirmed reading of
        the 0x10 flag: use it only for diagnostics and simulation, never to drive hardware."""
        self.socket_path = socket_path
        self.client_name = client_name
        self.subscribe_mask = int(subscribe_mask)
        self.auto_reconnect = bool(auto_reconnect)
        self.connect_timeout_s = float(connect_timeout_s)
        self.backoff_s = (float(backoff_s[0]), float(backoff_s[1]))
        self.poll_s = float(poll_s)
        self.accept_state18 = bool(accept_state18)
        if self.accept_state18:
            logger.warning("vut: raw state 18 accepted as tracking (diagnostic/simulation only)")

        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._stop = threading.Event()
        self._connected = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self._rid = itertools.count(1)
        self._pending: dict[int, tuple[threading.Event, list[tuple[int, bytes]]]] = {}

        self._latest: dict[int, TrackerPose] = {}
        self._states: dict[int, int] = {}
        self._names: dict[int, str] = {}
        self._epochs: dict[int, int] = {}
        self._transitions: deque[tuple[int, int, int | None, int]] = deque(maxlen=1000)
        self._pose_listeners: list[PoseListener] = []
        self._status_listeners: list[StatusListener] = []
        self._connection_listeners: list[ConnectionListener] = []

        self.server_version: int | None = None
        self.session_id: int | None = None
        self.last_error: str = ""
        self._counters = {
            "connections": 0,
            "disconnects": 0,
            "connect_failures": 0,
            "poses": 0,
            "statuses": 0,
            "bad_packets": 0,
            "unknown_messages": 0,
        }

    # ------------------------------------------------------------- lifecycle

    def add_listener(
        self,
        on_pose: PoseListener | None = None,
        on_status: StatusListener | None = None,
        on_connection: ConnectionListener | None = None,
    ) -> None:
        """Register callbacks; do it before ``start()`` (they run on the reader thread)."""
        if on_pose is not None:
            self._pose_listeners.append(on_pose)
        if on_status is not None:
            self._status_listeners.append(on_status)
        if on_connection is not None:
            self._connection_listeners.append(on_connection)

    def start(self) -> "VutClient":
        if self._thread is not None:
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vut-client", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None

    def __enter__(self) -> "VutClient":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    def wait_connected(self, timeout_s: float) -> bool:
        return self._connected.wait(timeout_s)

    # ------------------------------------------------------------- reader thread

    def _run(self) -> None:
        backoff = self.backoff_s[0]
        while not self._stop.is_set():
            try:
                sock = self._open()
            except (OSError, ProtocolError, TimeoutError) as exc:
                self._count("connect_failures")
                self._set_error(f"connect {self.socket_path}: {exc}")
                if not self.auto_reconnect:
                    return
                self._stop.wait(backoff)
                backoff = min(backoff * 2.0, self.backoff_s[1])
                continue
            backoff = self.backoff_s[0]
            try:
                self._serve(sock)
            finally:
                self._drop(sock)
            if not self.auto_reconnect:
                return
            self._stop.wait(self.backoff_s[0])

    def _open(self) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            sock.settimeout(self.connect_timeout_s)
            sock.connect(self.socket_path)
            sock.sendall(encode_hello(self.client_name, self.subscribe_mask))
            deadline = time.monotonic() + self.connect_timeout_s
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("no HELLO_ACK")
                sock.settimeout(remaining)
                try:
                    data = sock.recv(MAX_PACKET)
                except socket.timeout as exc:
                    raise TimeoutError("no HELLO_ACK") from exc
                if not data:
                    raise ConnectionError("server closed during the handshake")
                msg_type, _rid, payload = decode_message(data)
                if msg_type == MsgType.HELLO_ACK:
                    self.server_version, self.session_id, _ = decode_hello_ack(payload)
                    break
                self._handle(msg_type, _rid, payload, time.monotonic_ns())
        except BaseException:
            sock.close()
            raise
        sock.settimeout(self.poll_s)
        with self._lock:
            self._sock = sock
            self._states.clear()  # nothing is trusted until the server reports it again
        self._count("connections")
        self._connected.set()
        logger.info(
            "vut: connected to %s (server v%s, session %s)",
            self.socket_path, self.server_version, self.session_id,
        )
        self._notify_connection(True)
        # Seed device states (status events only arrive on changes).
        rid = next(self._rid)
        try:
            self._send(encode_message(MsgType.LIST_DEVICES, request_id=rid), sock)
        except OSError:
            pass
        return sock

    def _serve(self, sock: socket.socket) -> None:
        while not self._stop.is_set():
            try:
                data = sock.recv(MAX_PACKET)
            except socket.timeout:
                continue
            except OSError as exc:
                if not self._stop.is_set():
                    self._set_error(f"recv: {exc}")
                return
            if not data:
                if not self._stop.is_set():
                    self._set_error("server closed the connection")
                return
            recv_ns = time.monotonic_ns()
            try:
                msg_type, rid, payload = decode_message(data)
                self._handle(msg_type, rid, payload, recv_ns)
            except ProtocolError as exc:
                self._count("bad_packets")
                self._set_error(f"bad packet: {exc}", level=logging.DEBUG)

    def _drop(self, sock: socket.socket) -> None:
        was_connected = self._connected.is_set()
        self._connected.clear()
        with self._lock:
            self._sock = None
            self._states.clear()
            pending = list(self._pending.values())
        for event, _box in pending:
            event.set()  # wake waiters; they see an empty box and time out cleanly
        try:
            sock.close()
        except OSError:
            pass
        if was_connected:
            self._count("disconnects")
            if self._stop.is_set():
                logger.info("vut: disconnected from %s", self.socket_path)
            else:
                logger.warning("vut: disconnected from %s (%s)", self.socket_path, self.last_error)
            self._notify_connection(False)

    def _handle(self, msg_type: int, rid: int, payload: bytes, recv_ns: int) -> None:
        if msg_type == MsgType.EVT_POSE:
            device_id = COUNT.unpack_from(payload)[0] if len(payload) >= COUNT.size else 0
            with self._lock:
                state = self._states.get(device_id)
                epoch = self._epochs.get(device_id, 0)
            pose = dataclasses.replace(
                decode_pose(payload, recv_ns, state),
                tracking=interpret_state(state, self.accept_state18),
                valid_epoch=epoch,
            )
            with self._lock:
                self._latest[pose.device_id] = pose
                if pose.serial:
                    self._names.setdefault(pose.device_id, pose.serial)
                self._counters["poses"] += 1
            for cb in self._pose_listeners:
                self._call(cb, pose)
        elif msg_type == MsgType.EVT_STATUS:
            status = decode_status(payload, recv_ns)
            self._set_state(status.device_id, status.state, recv_ns)
            with self._lock:
                self._counters["statuses"] += 1
            for cb in self._status_listeners:
                self._call(cb, status)
        elif msg_type == MsgType.LIST_DEVICES_RESP:
            devices = decode_device_list(payload)
            for dev in devices:
                self._set_state(dev.device_id, dev.state, recv_ns)
                with self._lock:
                    if dev.name:
                        self._names[dev.device_id] = dev.name
            self._resolve(rid, msg_type, payload)
        elif msg_type in (MsgType.DEVICE_STATE_RESP, MsgType.STATS_RESP, MsgType.HELLO_ACK):
            self._resolve(rid, msg_type, payload)
        else:
            self._count("unknown_messages")

    def _set_state(self, device_id: int, state: int, recv_ns: int) -> None:
        with self._lock:
            old = self._states.get(device_id)
            self._states[device_id] = int(state)
            was = interpret_state(old, self.accept_state18)
            now = interpret_state(state, self.accept_state18)
            if was != TrackingStatus.POSE and now == TrackingStatus.POSE:
                self._epochs[device_id] = self._epochs.get(device_id, 0) + 1
            if old != state:
                self._transitions.append((recv_ns, device_id, old, int(state)))
        if old != state:
            logger.info(
                "vut: device %d %s -> %s (%s -> %s)", device_id, state_label(old),
                state_label(state), was.name, now.name,
            )

    # ------------------------------------------------------------- requests

    def _send(self, data: bytes, sock: socket.socket | None = None) -> None:
        sock = sock or self._sock
        if sock is None:
            raise ConnectionError("not connected")
        with self._send_lock:
            sock.sendall(data)

    def _resolve(self, rid: int, msg_type: int, payload: bytes) -> None:
        with self._lock:
            waiter = self._pending.get(rid)
        if waiter is not None:
            waiter[1].append((msg_type, payload))
            waiter[0].set()

    def _request(self, msg_type: int, payload: bytes, expect: int, timeout_s: float) -> bytes:
        rid = next(self._rid)
        event = threading.Event()
        box: list[tuple[int, bytes]] = []
        with self._lock:
            self._pending[rid] = (event, box)
        try:
            self._send(encode_message(msg_type, payload, rid))
            if not event.wait(timeout_s) or not box:
                raise TimeoutError(f"no response to {MsgType(msg_type).name}")
            got, data = box[0]
            if got != expect:
                raise ProtocolError(f"expected {MsgType(expect).name}, got 0x{got:02x}")
            return data
        finally:
            with self._lock:
                self._pending.pop(rid, None)

    def list_devices(self, timeout_s: float = 1.0) -> list[DeviceInfo]:
        payload = self._request(MsgType.LIST_DEVICES, b"", MsgType.LIST_DEVICES_RESP, timeout_s)
        return decode_device_list(payload)

    def get_device_state(self, device_id: int, timeout_s: float = 1.0) -> tuple[DeviceInfo, int] | None:
        payload = self._request(
            MsgType.GET_DEVICE_STATE, GET_STATE_REQ.pack(device_id), MsgType.DEVICE_STATE_RESP, timeout_s
        )
        return decode_device_state(payload)

    def get_server_stats(self, timeout_s: float = 1.0) -> ServerStats:
        return decode_stats(self._request(MsgType.GET_STATS, b"", MsgType.STATS_RESP, timeout_s))

    def set_subscription(self, mask: int) -> None:
        self.subscribe_mask = int(mask)
        self._send(encode_message(MsgType.SUBSCRIBE, SUBSCRIBE.pack(self.subscribe_mask)))

    # ------------------------------------------------------------- accessors

    def states(self) -> dict[int, int]:
        with self._lock:
            return dict(self._states)

    def state(self, device_id: int) -> int | None:
        with self._lock:
            return self._states.get(device_id)

    def tracking(self, device_id: int) -> TrackingStatus:
        """Current interpreted status (INVALID while unknown or disconnected)."""
        return interpret_state(self.state(device_id), self.accept_state18)

    def valid_epoch(self, device_id: int) -> int:
        with self._lock:
            return self._epochs.get(device_id, 0)

    def names(self) -> dict[int, str]:
        with self._lock:
            return dict(self._names)

    def transitions(self) -> list[tuple[int, int, int | None, int]]:
        """(recv_ns, device_id, old_state, new_state); old is None for a first report."""
        with self._lock:
            return list(self._transitions)

    def counters(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)

    def resolve_device(self, device_id: int | None = None, serial: str | None = None) -> int | None:
        """Pick a device: by serial, by id, or the only one known. Several and no choice → None."""
        with self._lock:
            known = set(self._latest) | set(self._states)
            if serial is not None:
                for dev in sorted(known):
                    name = self._names.get(dev, "")
                    pose = self._latest.get(dev)
                    if serial in (name, pose.serial if pose else ""):
                        return dev
                return None
            if device_id is not None:
                return device_id
            return next(iter(known)) if len(known) == 1 else None

    def latest(self, device_id: int | None = None, serial: str | None = None) -> TrackerPose | None:
        """Newest pose of the chosen device, whatever its state or age."""
        dev = self.resolve_device(device_id, serial)
        if dev is None:
            return None
        with self._lock:
            return self._latest.get(dev)

    def latest_valid(
        self,
        device_id: int | None = None,
        serial: str | None = None,
        max_age_s: float = DEFAULT_MAX_AGE_S,
        require: str = "position",
    ) -> TrackerPose | None:
        """Newest pose only if connected, fresh, and the device's *current* state allows it.

        ``require="position"`` needs ``TrackingStatus.POSE``; ``"rotation"`` also accepts
        ``ROTATION_ONLY``. The returned pose's ``tracking``/``valid_epoch`` are re-stamped with the
        current values.
        """
        if require not in ("position", "rotation"):
            raise ValueError("require must be 'position' or 'rotation'")
        if not self.connected:
            return None
        dev = self.resolve_device(device_id, serial)
        if dev is None:
            return None
        with self._lock:
            pose = self._latest.get(dev)
            state = self._states.get(dev)
        if pose is None or state is None:
            return None
        status = interpret_state(state, self.accept_state18)
        ok = {TrackingStatus.POSE} if require == "position" else {TrackingStatus.POSE, TrackingStatus.ROTATION_ONLY}
        if status not in ok or pose.age_s() > max_age_s:
            return None
        return dataclasses.replace(pose, tracking=status, valid_epoch=self.valid_epoch(dev))

    # ------------------------------------------------------------- helpers

    def _count(self, key: str) -> None:
        with self._lock:
            self._counters[key] += 1

    def _set_error(self, message: str, level: int = logging.DEBUG) -> None:
        self.last_error = message
        logger.log(level, "vut: %s", message)

    def _notify_connection(self, up: bool) -> None:
        for cb in self._connection_listeners:
            self._call(cb, up)

    @staticmethod
    def _call(cb: Callable[[object], None], arg: object) -> None:
        try:
            cb(arg)
        except Exception:
            logger.exception("vut listener failed")


def quat_to_matrix(q_xyzw: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix of a unit quaternion (qx, qy, qz, qw)."""
    x, y, z, w = (float(v) for v in np.asarray(q_xyzw, dtype=np.float64) / np.linalg.norm(q_xyzw))
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    """Smallest rotation angle between two unit quaternions (deg)."""
    d = abs(float(np.dot(np.asarray(q1, float), np.asarray(q2, float))))
    return math.degrees(2.0 * math.acos(min(1.0, d)))
