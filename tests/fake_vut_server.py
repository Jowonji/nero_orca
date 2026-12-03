"""In-process fake of VIVE Hub's tracker_server SDK socket, for tests (no hardware).

Speaks the same SEQPACKET wire protocol as the real daemon, on a Linux abstract socket address
(no file to clean up). Each instance serves one client at a time; tests push events with
``send_pose`` / ``send_status`` / ``send_raw`` and inspect ``received``.
"""

from __future__ import annotations

import os
import socket
import struct
import threading
import time

from tracker.vut_client import (
    DEVICE_INFO,
    GET_STATE_RESP,
    HEADER,
    HELLO_ACK,
    POSE_EVENT,
    SERVER_STATS,
    STATUS_EVENT,
    MsgType,
    decode_message,
    encode_message,
)


def unique_address(tag: str = "vut") -> str:
    return f"\0nero_orca_test_{tag}_{os.getpid()}_{time.monotonic_ns()}"


def pose_payload(
    device_id: int = 3,
    position=(0.1, 0.2, 0.3),
    quat=(0.0, 0.0, 0.0, 1.0),
    timestamp_ns: int | None = None,
    serial: bytes = b"FAKE0001",
    flags: int = 0,
) -> bytes:
    ts = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
    return POSE_EVENT.pack(device_id, flags, ts, *position, *quat, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, serial)


def status_payload(device_id: int = 3, state: int = 2, error: int = 0, timestamp_ns: int | None = None) -> bytes:
    ts = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
    return STATUS_EVENT.pack(device_id, state, error, 0, ts)


class FakeVutServer:
    def __init__(self, address: str | None = None, ack_hello: bool = True) -> None:
        self.address = address or unique_address()
        self.ack_hello = ack_hello
        self.devices: list[tuple[int, int, bytes]] = [(3, 2, b"FAKE0001")]  # (id, state, name)
        self.received: list[tuple[int, int, bytes]] = []  # (type, request_id, payload)
        self.connections = 0
        self._client: socket.socket | None = None
        self._client_ready = threading.Event()
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._srv.bind(self.address)
        self._srv.listen(4)
        self._srv.settimeout(0.05)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- control

    def wait_client(self, timeout: float = 2.0) -> bool:
        return self._client_ready.wait(timeout)

    def wait_for(self, msg_type: int, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if any(t == msg_type for t, _, _ in self.received):
                return True
            time.sleep(0.005)
        return False

    def send_raw(self, data: bytes) -> None:
        assert self._client is not None, "no client"
        self._client.send(data)

    def send_pose(self, **kw) -> None:
        self.send_raw(encode_message(MsgType.EVT_POSE, pose_payload(**kw)))

    def send_status(self, **kw) -> None:
        self.send_raw(encode_message(MsgType.EVT_STATUS, status_payload(**kw)))

    def drop_client(self) -> None:
        c, self._client = self._client, None
        self._client_ready.clear()
        if c is not None:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # the serving thread sees EOF and closes the socket itself

    def close(self) -> None:
        self._stop.set()
        self.drop_client()
        self._thread.join(timeout=2.0)
        self._srv.close()

    # ---------------------------------------------------------------- server loop

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except (socket.timeout, OSError):
                continue
            self.drop_client()
            self.connections += 1
            conn.settimeout(0.05)
            try:
                self._serve(conn)
            finally:
                if self._client is conn:
                    self._client = None
                    self._client_ready.clear()
                conn.close()

    def _serve(self, conn: socket.socket) -> None:
        while not self._stop.is_set():
            try:
                data = conn.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                return
            if not data:
                return
            msg_type, rid, payload = decode_message(data)
            self.received.append((msg_type, rid, payload))
            try:
                self._reply(conn, msg_type, rid, payload)
            except OSError:
                return  # client went away mid-reply

    def _reply(self, conn: socket.socket, msg_type: int, rid: int, payload: bytes) -> None:
        if msg_type == MsgType.HELLO:
            if not self.ack_hello:
                return
            ack = HELLO_ACK.pack(1, 0, 42, time.monotonic_ns())
            conn.send(encode_message(MsgType.HELLO_ACK, ack, rid))
            self._client = conn
            self._client_ready.set()
        elif msg_type == MsgType.LIST_DEVICES:
            body = struct.pack("<I", len(self.devices)) + b"".join(
                DEVICE_INFO.pack(d, s, n) for d, s, n in self.devices
            )
            conn.send(encode_message(MsgType.LIST_DEVICES_RESP, body, rid))
        elif msg_type == MsgType.GET_DEVICE_STATE:
            (dev,) = struct.unpack("<I", payload)
            match = [d for d in self.devices if d[0] == dev]
            body = (
                GET_STATE_RESP.pack(1, match[0][0], match[0][1], match[0][2], time.monotonic_ns())
                if match
                else GET_STATE_RESP.pack(0, 0, 0, b"", 0)
            )
            conn.send(encode_message(MsgType.DEVICE_STATE_RESP, body, rid))
        elif msg_type == MsgType.GET_STATS:
            body = SERVER_STATS.pack(1, len(self.devices), self.connections, 10, 0, 5_000_000_000, time.monotonic_ns())
            conn.send(encode_message(MsgType.STATS_RESP, body, rid))


assert HEADER.size == 12
