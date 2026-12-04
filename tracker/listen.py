#!/usr/bin/env python3
"""Watch VIVE Ultimate Tracker poses from the VIVE Hub daemon; optionally save the raw stream.

Needs VIVE Hub for Linux running (it starts ``tracker_server``, which opens ``/tmp/vut.sock``)
and a paired tracker. Nothing here talks to the robot.

    PY=../orca_teleop/.venv/bin/python
    $PY -m tracker.listen                          # 10 s, one line per tracker per second
    $PY -m tracker.listen --seconds 0              # until Ctrl+C
    $PY -m tracker.listen --seconds 30 --out datasets/tracker/static_30s.npz   # raw log
    $PY -m tracker.listen --serial FA61N3B00323    # pick one tracker when several are paired
    $PY -m tracker.listen --diag-accept-state18    # diagnostics only: raw state 18 counts as POSE

Each line shows the raw device state (Ready / Rotation only / State 18 ...) with the interpreted
tracking status (POSE / ROTATION_ONLY / INVALID, ``vut_client.interpret_state``), the receive rate,
the latency (receive time - server timestamp, same CLOCK_MONOTONIC), the raw OpenVR position,
and the change since the first pose: Δpos in cm and Δrot as a world-frame rotation vector in deg
(use it for the axis check: move/rotate along one axis at a time). The end summary has rate,
gaps, latency and the static jitter (hold the tracker still for that), over all poses and over
poses received while READY, plus every state transition and the client counters.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from rawfile import create_new, require_new
from tracker.stats import format_summary, summarize
from tracker.vut_client import (
    DEFAULT_SOCKET,
    TrackerPose,
    TrackerStatus,
    TrackingStatus,
    VutClient,
    interpret_state,
    state_label,
)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def rotvec_deg(q: np.ndarray) -> np.ndarray:
    """Rotation vector (deg) of a unit quaternion (qx, qy, qz, qw), shortest way round."""
    q = q if q[3] >= 0 else -q
    s = float(np.linalg.norm(q[:3]))
    if s < 1e-9:
        return np.zeros(3)
    angle = 2.0 * math.atan2(s, q[3])
    return np.degrees(q[:3] / s * angle)


class Recorder:
    """Collects poses and statuses from the reader thread (list.append is atomic)."""

    def __init__(self) -> None:
        self.poses: list[TrackerPose] = []
        self.statuses: list[TrackerStatus] = []

    def on_pose(self, pose: TrackerPose) -> None:
        self.poses.append(pose)

    def on_status(self, status: TrackerStatus) -> None:
        self.statuses.append(status)

    def arrays(self, device_id: int | None = None) -> dict[str, np.ndarray]:
        poses = [p for p in self.poses if device_id is None or p.device_id == device_id]
        state = [-1 if p.state is None else p.state for p in poses]
        return {
            "device_id": np.array([p.device_id for p in poses], dtype=np.uint32),
            "serial": np.array([p.serial for p in poses], dtype="U32"),
            "timestamp_ns": np.array([p.timestamp_ns for p in poses], dtype=np.int64),
            "recv_ns": np.array([p.recv_ns for p in poses], dtype=np.int64),
            "position": np.array([p.position for p in poses], dtype=np.float64).reshape(-1, 3),
            "orientation_xyzw": np.array([p.orientation for p in poses], dtype=np.float64).reshape(-1, 4),
            "velocity": np.array([p.velocity for p in poses], dtype=np.float64).reshape(-1, 3),
            "angular_velocity": np.array([p.angular_velocity for p in poses], dtype=np.float64).reshape(-1, 3),
            "flags": np.array([p.flags for p in poses], dtype=np.uint32),
            "state": np.array(state, dtype=np.int16),  # raw, -1 = unknown
            "tracking": np.array([int(p.tracking) for p in poses], dtype=np.int8),  # TrackingStatus
            "valid_epoch": np.array([p.valid_epoch for p in poses], dtype=np.int32),
        }

    def status_arrays(self) -> dict[str, np.ndarray]:
        s = self.statuses
        return {
            "status_device_id": np.array([x.device_id for x in s], dtype=np.uint32),
            "status_state": np.array([x.state for x in s], dtype=np.int16),
            "status_error_code": np.array([x.error_code for x in s], dtype=np.uint32),
            "status_timestamp_ns": np.array([x.timestamp_ns for x in s], dtype=np.int64),
            "status_recv_ns": np.array([x.recv_ns for x in s], dtype=np.int64),
        }


def _line(cli: VutClient, dev: int, origin: dict[int, TrackerPose], window: dict[int, list[TrackerPose]]) -> str:
    pose = cli.latest(device_id=dev)
    state = f"{state_label(cli.state(dev))}/{cli.tracking(dev).name}"
    recent = window.get(dev, [])
    if pose is None:
        return f"dev {dev} [{state}] no pose"
    rate = len(recent)
    lat = np.array([p.latency_s * 1e3 for p in recent]) if recent else np.array([float("nan")])
    o = origin.setdefault(dev, pose)
    dpos = (pose.position - o.position) * 100.0
    drot = rotvec_deg(quat_mul(pose.orientation, quat_conj(o.orientation)))
    p, q = pose.position, pose.orientation
    return (
        f"dev {dev} {pose.serial or '?'} [{state}] {rate:3d} Hz lat {np.median(lat):5.2f}/{lat.max():5.2f} ms "
        f"pos ({p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}) m quat ({q[0]:+.3f} {q[1]:+.3f} {q[2]:+.3f} {q[3]:+.3f}) "
        f"Δpos ({dpos[0]:+5.1f} {dpos[1]:+5.1f} {dpos[2]:+5.1f}) cm "
        f"Δrot ({drot[0]:+6.1f} {drot[1]:+6.1f} {drot[2]:+6.1f}) deg"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", default=DEFAULT_SOCKET, help="tracker_server SDK socket")
    parser.add_argument("--seconds", type=float, default=10.0, help="run time; 0 = until Ctrl+C")
    parser.add_argument("--serial", default=None, help="only this tracker (serial number)")
    parser.add_argument("--out", type=Path, default=None,
                        help="save raw poses/statuses (.npz); an existing file is never overwritten")
    parser.add_argument("--gap-ms", type=float, default=50.0, help="dropout threshold for the summary")
    parser.add_argument("--quiet", action="store_true", help="no per-second lines")
    parser.add_argument("--diag-accept-state18", action="store_true",
                        help="diagnostics only: interpret raw state 18 as POSE (unconfirmed 0x10 flag)")
    args = parser.parse_args()
    if args.out is not None:
        args.out = require_new(args.out, ".npz")  # refuse a reused name before recording
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    rec = Recorder()
    window: dict[int, list[TrackerPose]] = {}
    window_lock = threading.Lock()

    def on_pose(pose: TrackerPose) -> None:
        rec.on_pose(pose)
        with window_lock:
            window.setdefault(pose.device_id, []).append(pose)

    cli = VutClient(args.socket, client_name="nero_orca_listen", accept_state18=args.diag_accept_state18)
    cli.add_listener(on_pose=on_pose, on_status=rec.on_status)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    start_ns = time.monotonic_ns()
    cli.start()
    if not cli.wait_connected(3.0):
        logging.warning("not connected to %s yet (%s); is VIVE Hub running? retrying ...",
                        args.socket, cli.last_error)
    else:
        try:
            for d in cli.list_devices():
                logging.info("device %d name=%r state=%s", d.device_id, d.name, state_label(d.state))
            st = cli.get_server_stats()
            logging.info("server: sessions=%d devices=%d events_sent=%d dropped=%d uptime=%.0f s",
                         st.session_count, st.device_count, st.events_sent_total,
                         st.events_dropped_total, st.uptime_ns * 1e-9)
        except (TimeoutError, OSError) as exc:
            logging.warning("query failed: %s", exc)

    origin: dict[int, TrackerPose] = {}
    deadline = None if args.seconds <= 0 else time.monotonic() + args.seconds
    while not stop.is_set() and (deadline is None or time.monotonic() < deadline):
        stop.wait(1.0)
        with window_lock:
            snap = {k: list(v) for k, v in window.items()}
            window.clear()
        if args.quiet:
            continue
        devs = sorted(set(cli.states()) | set(snap) | set(origin))
        if args.serial is not None:
            dev = cli.resolve_device(serial=args.serial)
            devs = [dev] if dev is not None else []
        if not devs:
            print(f"[{'connected' if cli.connected else 'DISCONNECTED'}] no tracker yet", flush=True)
        for dev in devs:
            print(_line(cli, dev, origin, snap), flush=True)
    cli.stop()

    print("\n==== summary ====")
    chosen = cli.resolve_device(serial=args.serial) if args.serial else None
    devices = sorted({p.device_id for p in rec.poses}) if chosen is None else [chosen]
    for dev in devices:
        a = rec.arrays(dev)
        print(f"-- device {dev} ({a['serial'][0] if a['serial'].size else '?'}) all poses")
        print(format_summary(summarize(a["timestamp_ns"], a["recv_ns"], a["position"],
                                       a["orientation_xyzw"], gap_threshold_ms=args.gap_ms)))
        ready = a["tracking"] == int(TrackingStatus.POSE)
        counts = {state_label(int(s)) if s >= 0 else "Unknown": int(np.count_nonzero(a["state"] == s))
                  for s in np.unique(a["state"])}
        tcounts = {TrackingStatus(int(s)).name: int(np.count_nonzero(a["tracking"] == s))
                   for s in np.unique(a["tracking"])}
        print(f"poses by raw state at arrival: {counts}")
        print(f"poses by tracking status at arrival: {tcounts}  valid epochs seen: "
              f"{sorted(set(a['valid_epoch'].tolist()))}")
        if 2 <= np.count_nonzero(ready) < a["state"].size:
            print(f"-- device {dev} POSE-valid poses only")
            print(format_summary(summarize(a["timestamp_ns"][ready], a["recv_ns"][ready],
                                           a["position"][ready], a["orientation_xyzw"][ready],
                                           gap_threshold_ms=args.gap_ms)))
    print("state transitions:")
    for recv_ns, dev, old, new in cli.transitions():
        was = interpret_state(old, cli.accept_state18).name
        now = interpret_state(new, cli.accept_state18).name
        print(f"  t={(recv_ns - start_ns) * 1e-9:8.3f} s dev {dev}: {state_label(old)} -> {state_label(new)}"
              f"  ({was} -> {now})")
    print(f"client: {cli.counters()}  last_error={cli.last_error!r}")

    if args.out is not None:
        meta = {
            "socket": args.socket,
            "server_version": cli.server_version,
            "start_monotonic_ns": start_ns,
            "frame": "OpenVR right-handed (y up), metres; orientation qx,qy,qz,qw",
            "state": "raw device state as sent by the server (-1 unknown)",
            "tracking": "interpreted TrackingStatus: 0 INVALID, 1 ROTATION_ONLY, 2 POSE",
            "accept_state18": cli.accept_state18,
            "counters": cli.counters(),
            "transitions": cli.transitions(),
            "argv": sys.argv,
        }
        fh, path = create_new(args.out, ".npz")
        with fh:
            np.savez_compressed(fh, **rec.arrays(chosen), **rec.status_arrays(),
                                meta=np.array(json.dumps(meta)))
        if path != args.out:
            print(f"note: {args.out} appeared during the run; saved under a new name")
        print(f"saved {len(rec.poses)} poses, {len(rec.statuses)} statuses -> {path}")


if __name__ == "__main__":
    main()
