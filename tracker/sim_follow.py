#!/usr/bin/env python3
"""MuJoCo-only check of the calibrated tracker driving the Nero arm (no hardware, by construction).

The Nero arm and the Orca hand are both ``sim``: this script has no option to change that. The
hand stays at its home pose (finger input from Rokoko is the P4 integration step). The arm follows
the calibrated wrist through ``NeroArmIK``'s robot-frame input: position only by default,
``--orientation`` for the 6-DoF mode.

    PY=../orca_teleop/.venv/bin/python
    $PY -m tracker.sim_follow                    # position follow
    $PY -m tracker.sim_follow --orientation      # position + orientation (6-DoF IK)

Once a second the terminal shows the tracker state, whether the arm is holding, the wrist motion
in base axes since the current anchor, and the EE target motion, so direction and scale can be
compared directly (scale = ``translation_scale`` in the calibration file, default 1.0; the free
mode clamps the EE to ±25/30/25 cm around the home and caps it at 0.8 m/s).
"""

from __future__ import annotations

import argparse
import logging
import queue
import signal
import threading
import time
from pathlib import Path

import numpy as np

from tracker.arm_source import TrackerArmSource, check_state18_policy
from tracker.calibration import DEFAULT_CONFIG, TrackerCalibration
from tracker.vut_client import DEFAULT_SOCKET, VutClient, state_label

NERO_OUTPUT = "sim"  # fixed: this script never drives hardware
ORCA_OUTPUT = "sim"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--socket", default=DEFAULT_SOCKET)
    parser.add_argument("--orientation", action="store_true", help="6-DoF: follow the wrist orientation too")
    parser.add_argument("--control-hz", type=float, default=15.0)
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = Ctrl+C)")
    parser.add_argument("--no-viewer", dest="viewer", action="store_false")
    parser.add_argument("--diag-accept-state18", action="store_true",
                        help="simulation/diagnostics only: treat raw state 18 as POSE")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s | %(message)s", datefmt="%H:%M:%S")
    check_state18_policy(args.diag_accept_state18, NERO_OUTPUT, ORCA_OUTPUT)

    from combined_sink import CombinedNeroOrcaSink
    from orca_teleop.pipeline import _SHUTDOWN

    calib = TrackerCalibration.load(args.config)
    sink = CombinedNeroOrcaSink(
        control_hz=args.control_hz, show_viewer=args.viewer,
        nero_output=NERO_OUTPUT, orca_output=ORCA_OUTPUT, track_orientation=args.orientation,
    )
    sink.connect()
    sink.set_robot_frame_scale(calib.translation_scale)
    cli = VutClient(args.socket, client_name="nero_orca_sim_follow", accept_state18=args.diag_accept_state18)
    cli.start()
    source = TrackerArmSource(cli, calib, sink, use_orientation=args.orientation)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    actions: queue.Queue = queue.Queue()
    actions.put(sink.home_position())
    threading.Thread(target=source.run, args=(stop,), name="tracker-arm", daemon=True).start()

    def status() -> None:
        ik = sink._arm_ik
        anchor_wrist = None
        anchor_epoch = None
        t_end = None if args.seconds <= 0 else time.monotonic() + args.seconds
        while not stop.wait(1.0):
            if t_end is not None and time.monotonic() > t_end:
                stop.set()
                break
            pose = cli.latest(serial=calib.serial or None)
            st = f"{state_label(cli.state(pose.device_id))}/{cli.tracking(pose.device_id).name}" if pose else "no tracker"
            hold = "HOLD" if sink.arm_holding else "FOLLOW"
            xyz = source.last_base_xyz
            if not source.valid or xyz is None:
                anchor_wrist = None
                print(f"[{st}] {hold}  tracker invalid", flush=True)
                continue
            if anchor_wrist is None or source.last_epoch != anchor_epoch or sink.arm_holding:
                anchor_wrist, anchor_epoch = xyz.copy(), source.last_epoch
            dw = (xyz - anchor_wrist) * 100
            dt = (ik._target - ik._anchor_ee) * 100
            print(f"[{st}] {hold} epoch {source.last_epoch}  wrist Δ ({dw[0]:+6.1f} {dw[1]:+6.1f} {dw[2]:+6.1f}) cm"
                  f"  EE target Δ ({dt[0]:+6.1f} {dt[1]:+6.1f} {dt[2]:+6.1f}) cm", flush=True)
        actions.put(_SHUTDOWN)

    threading.Thread(target=status, name="status", daemon=True).start()
    try:
        sink.run_loop(actions, stop)
    finally:
        stop.set()
        cli.stop()
        sink.close()
        print(f"tracker source: {source.counts}")


if __name__ == "__main__":
    main()
