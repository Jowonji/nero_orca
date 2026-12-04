#!/usr/bin/env python3
"""MuJoCo-only tracker (+ Rokoko) teleop of Nero + Orca (no hardware, by construction).

The Nero arm and the Orca hand are both ``sim``: this script has no option to change that.

- Arm: the calibrated tracker (distal forearm) through ``NeroArmIK``'s robot-frame input with the
  ``wrist_axis`` IK target (Orca wrist joint anchor; the Orca wrist angle never moves the arm).
  Position only by default, ``--orientation`` for the 6-DoF mode.
- ``--rokoko``: the glove drives the Orca fingers (existing retargeter) and the Orca wrist
  (glove hand vs tracker forearm, ``tracker.wrist_flex``). The glove never feeds the arm.

    PY=../orca_teleop/.venv/bin/python
    $PY -m tracker.sim_follow                                  # arm position only
    $PY -m tracker.sim_follow --orientation                    # arm 6-DoF
    $PY -m tracker.sim_follow --orientation --rokoko           # + Orca fingers and wrist
    $PY -m tracker.sim_follow ... --log datasets/tracker/<name>.npz   # per-tick record (never overwrites)

Once a second the terminal shows the tracker state, HOLD/FOLLOW, the wrist motion in base axes since
the current anchor, the EE target motion, the IK error and, with ``--rokoko``, the Orca wrist
command (scale = ``translation_scale`` in the calibration file, default 1.0; the free mode clamps
the EE to ±25/30/25 cm around the home and caps it at 0.8 m/s).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from rawfile import create_new, require_new
from tracker.arm_source import TrackerArmSource, check_state18_policy
from tracker.calibration import DEFAULT_CONFIG, TrackerCalibration, quat_to_matrix
from tracker.vut_client import DEFAULT_SOCKET, VutClient, state_label
from tracker.wrist_flex import ForearmCalibration, WristFlexEstimator, hand_sin_elevation

NERO_OUTPUT = "sim"  # fixed: this script never drives hardware
ORCA_OUTPUT = "sim"
IK_TARGET = "wrist_axis"  # tracker mode: the arm stops at the Orca wrist; the glove owns the wrist
ROKOKO_MAX_AGE_S = 0.25


def _default_urdf() -> str | None:
    roots = [os.environ.get("ORCAHAND_DESCRIPTION_DIR"), str(Path.home() / "workspace" / "orcahand_description")]
    for root in filter(None, roots):
        path = Path(root) / "v1" / "models" / "urdf" / "orcahand_right.urdf"
        if path.exists():
            return str(path)
    return None


class OrcaWristFromGlove:
    """Glove positions hook: Orca wrist = glove hand vs tracker forearm (holds on any invalid input)."""

    def __init__(self, cli: VutClient, serial: str | None, estimator: WristFlexEstimator, sink) -> None:
        self._cli, self._serial, self.est, self._sink = cli, serial, estimator, sink
        self._last: float | None = None
        self.last_frame = 0.0

    def __call__(self, positions) -> None:
        now = time.monotonic()
        dt = 0.0 if self._last is None else min(now - self._last, 0.2)
        self._last = now
        self.last_frame = now
        pose = self._cli.latest_valid(serial=self._serial, require="position")  # RO attitude jitters: hold
        r_wt = None if pose is None else quat_to_matrix(pose.orientation)
        cmd = self.est.update(r_wt, hand_sin_elevation(positions), dt)
        if cmd is not None:
            self._sink.set_orca_wrist(cmd)


class CommandPose:
    """IK target-frame pose for the *commanded* joints on a private MjData (the IK's own accuracy,
    separate from how closely the simulated actuators follow the command)."""

    def __init__(self, sink) -> None:
        import mujoco

        self._mj = mujoco
        self._model = sink._model
        self._data = mujoco.MjData(sink._model)

    def __call__(self, ik, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._data.qpos[:7] = q
        self._mj.mj_kinematics(self._model, self._data)
        return ik.ee_pose(self._data)


def rot_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(a @ b.T)) - 1.0) / 2.0))))


class TickLog:
    """Per-tick record of inputs, targets, the commanded and the simulated pose (saved with ``rawfile``)."""

    def __init_rows(self) -> None:
        self.rows: dict[str, list] = {k: [] for k in (
            "t", "tracker_valid", "epoch", "holding", "wrist_base", "target", "rot_target", "ee_pos", "ee_rot",
            "ee_pos_cmd", "ee_rot_cmd",
            "q_cmd", "q_sim", "orca_wrist_cmd", "orca_wrist_sim", "flex_sensitivity", "flex_holding")}

    def __init__(self, command_pose: CommandPose) -> None:
        self.__init_rows()
        self._command_pose = command_pose

    def sample(self, sink, source, wrist: OrcaWristFromGlove | None, t0: float) -> None:
        ik = sink._arm_ik
        with sink._lock:
            data = sink._data
            ee_pos, ee_rot = ik.ee_pose(data)
            ee_pos_cmd, ee_rot_cmd = self._command_pose(ik, np.array(sink._nero_cmd, dtype=np.float64))
            adr = ik._wrist_adr
            row = {
                "t": time.monotonic() - t0, "tracker_valid": source.valid,
                "epoch": -1 if source.last_epoch is None else source.last_epoch, "holding": ik.holding,
                "wrist_base": np.full(3, np.nan) if source.last_base_xyz is None else source.last_base_xyz,
                "target": ik._target.copy(), "rot_target": ik.ee_rotation_target, "ee_pos": ee_pos, "ee_rot": ee_rot,
                "ee_pos_cmd": ee_pos_cmd, "ee_rot_cmd": ee_rot_cmd,
                "q_cmd": np.array(sink._nero_cmd, dtype=np.float64), "q_sim": np.array(data.qpos[:7], dtype=np.float64),
                "orca_wrist_cmd": sink._wrist_deg(),
                "orca_wrist_sim": math.degrees(float(data.qpos[adr])) if adr is not None else np.nan,
                "flex_sensitivity": np.nan if wrist is None else wrist.est.sensitivity,
                "flex_holding": True if wrist is None else wrist.est.holding,
            }
        for k, v in row.items():
            self.rows[k].append(v)

    def save(self, path: Path, meta: dict) -> Path:
        fh, out = create_new(path, ".npz")
        with fh:
            np.savez_compressed(fh, **{k: np.asarray(v) for k, v in self.rows.items()}, meta=np.array(json.dumps(meta)))
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--socket", default=DEFAULT_SOCKET)
    parser.add_argument("--orientation", action="store_true", help="6-DoF: follow the forearm orientation too")
    parser.add_argument("--rokoko", action="store_true", help="Orca fingers + wrist from the Rokoko glove")
    parser.add_argument("--rokoko-port", type=int, default=None)
    parser.add_argument("--urdf-path", default=_default_urdf(), help="Orca hand URDF for retargeting")
    parser.add_argument("--wrist-gain", type=float, default=1.0, help="Orca wrist deg per deg of glove flexion")
    parser.add_argument("--control-hz", type=float, default=15.0)
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = Ctrl+C)")
    parser.add_argument("--log", type=Path, default=None, help="per-tick record (.npz); never overwrites")
    parser.add_argument("--no-viewer", dest="viewer", action="store_false")
    parser.add_argument("--diag-accept-state18", action="store_true",
                        help="simulation/diagnostics only: treat raw state 18 as POSE")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s | %(message)s", datefmt="%H:%M:%S")
    check_state18_policy(args.diag_accept_state18, NERO_OUTPUT, ORCA_OUTPUT)
    if args.log is not None:
        args.log = require_new(args.log, ".npz")
    calib = TrackerCalibration.load(args.config)
    if args.rokoko:
        if args.urdf_path is None:
            parser.error("--urdf-path is required for --rokoko (or export ORCAHAND_DESCRIPTION_DIR)")
        if not calib.forearm:
            parser.error("the calibration has no forearm block (tracker mode Orca wrist); see DEVELOPMENT_LOG 2026-12-04")

    from combined_sink import CombinedNeroOrcaSink
    from orca_teleop.pipeline import _SHUTDOWN

    sink = CombinedNeroOrcaSink(
        control_hz=args.control_hz, show_viewer=args.viewer, nero_output=NERO_OUTPUT, orca_output=ORCA_OUTPUT,
        track_orientation=args.orientation, ik_target=IK_TARGET,
    )
    sink.connect()
    sink.set_robot_frame_scale(calib.translation_scale)
    cli = VutClient(args.socket, client_name="nero_orca_sim_follow", accept_state18=args.diag_accept_state18)
    cli.start()
    source = TrackerArmSource(cli, calib, sink, use_orientation=args.orientation)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    actions: queue.Queue = queue.Queue(maxsize=8)
    actions.put(sink.home_position())
    threading.Thread(target=source.run, args=(stop,), name="tracker-arm", daemon=True).start()

    wrist = None
    if args.rokoko:
        from rokoko.retarget import RokokoHandRetargeter
        from rokoko.stream import DEFAULT_PORT, RokokoReceiver
        from rokoko.worker import rokoko_worker

        receiver = RokokoReceiver(args.rokoko_port or DEFAULT_PORT)
        # same settings as teleop.py --source rokoko (rokoko.worker.run_rokoko defaults)
        retargeter = RokokoHandRetargeter(getattr(sink, "retarget_model_path", None), args.urdf_path,
                                          smoothing=0.8, max_step_deg=30.0)
        estimator = WristFlexEstimator(ForearmCalibration.from_dict(calib.forearm), gain=args.wrist_gain)
        wrist = OrcaWristFromGlove(cli, calib.serial or None, estimator, sink)
        # No pitch/pose hooks: the glove must never write into the arm input in tracker mode.
        threading.Thread(target=rokoko_worker, args=(receiver, retargeter, actions, stop),
                         kwargs={"positions_hook": wrist}, name="rokoko", daemon=True).start()

    command_pose = CommandPose(sink)
    log = TickLog(command_pose) if args.log is not None else None
    t0 = time.monotonic()

    def status() -> None:
        ik = sink._arm_ik
        anchor_wrist = None
        anchor_epoch = None
        t_end = None if args.seconds <= 0 else time.monotonic() + args.seconds
        next_print = time.monotonic()
        while not stop.wait(1.0 / args.control_hz):
            now = time.monotonic()
            if log is not None:
                log.sample(sink, source, wrist, t0)
            if t_end is not None and now > t_end:
                stop.set()
                break
            if now < next_print:
                continue
            next_print = now + 1.0
            pose = cli.latest(serial=calib.serial or None)
            st = f"{state_label(cli.state(pose.device_id))}/{cli.tracking(pose.device_id).name}" if pose else "no tracker"
            hold = "HOLD" if sink.arm_holding else "FOLLOW"
            hand = ""
            if wrist is not None:
                age = now - wrist.last_frame
                cmd = sink._wrist_deg()
                hand = (f"  | orca wrist {cmd:+6.1f}°{' HOLD' if wrist.est.holding else ''}"
                        f" sens {wrist.est.sensitivity:.2f}" + ("  glove stale" if age > ROKOKO_MAX_AGE_S else ""))
            xyz = source.last_base_xyz
            if not source.valid or xyz is None:
                anchor_wrist = None
                print(f"[{st}] {hold}  tracker invalid{hand}", flush=True)
                continue
            if anchor_wrist is None or source.last_epoch != anchor_epoch or sink.arm_holding:
                anchor_wrist, anchor_epoch = xyz.copy(), source.last_epoch
            dw = (xyz - anchor_wrist) * 100
            dt = (ik._target - ik._anchor_ee) * 100
            with sink._lock:
                ee_pos, ee_rot = ik.ee_pose(sink._data)
                cmd_pos, cmd_rot = command_pose(ik, np.array(sink._nero_cmd, dtype=np.float64))
                target, rot_target = ik._target.copy(), ik.ee_rotation_target
            ik_mm, sim_mm = (float(np.linalg.norm(p - target)) * 1000 for p in (cmd_pos, ee_pos))
            ori = (f" {rot_angle_deg(rot_target, cmd_rot):3.1f}°" if args.orientation else "")
            ori_sim = (f" {rot_angle_deg(rot_target, ee_rot):3.1f}°" if args.orientation else "")
            print(f"[{st}] {hold} epoch {source.last_epoch}  wrist Δ ({dw[0]:+6.1f} {dw[1]:+6.1f} {dw[2]:+6.1f}) cm"
                  f"  EE target Δ ({dt[0]:+6.1f} {dt[1]:+6.1f} {dt[2]:+6.1f}) cm"
                  f"  IK {ik_mm:4.1f} mm{ori}  sim {sim_mm:4.1f} mm{ori_sim}" + hand, flush=True)
        try:
            actions.put_nowait(_SHUTDOWN)
        except queue.Full:
            pass

    threading.Thread(target=status, name="status", daemon=True).start()
    try:
        sink.run_loop(actions, stop)
    finally:
        stop.set()
        cli.stop()
        sink.close()
        print(f"tracker source: {source.counts}")
        if wrist is not None:
            print(f"orca wrist estimator: {wrist.est.counts}")
        if log is not None and log.rows["t"]:
            meta = {"argv": sys.argv, "ik_target": IK_TARGET, "orientation": args.orientation,
                    "rokoko": args.rokoko, "wrist_gain": args.wrist_gain, "control_hz": args.control_hz,
                    "calibration": calib.to_dict()}
            print(f"log -> {log.save(args.log, meta)}")


if __name__ == "__main__":
    main()
