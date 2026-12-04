#!/usr/bin/env python3
"""Scripted MuJoCo pick & place check (no hardware, no tracker, no glove): position-first down45 with
the table guard in ``--scene pick``. The wrist goes through the robot-frame input exactly as the
tracker's does, the Orca fingers get joint commands; the cube moves only by contact and friction.

    ../orca_teleop/.venv/bin/python sim_pick_check.py [down30|down45] [wrap|pinch]   # PASS: lifted >= 8 cm, placed <= 5 cm off

The sim arm sags a few cm under its command, so the hand is aligned closed-loop on the simulated
fingertips (an operator does the same by eye).
"""

from __future__ import annotations

import queue
import sys
import threading
import time

import mujoco
import numpy as np
from orca_core import OrcaJointPositions

from arm_ik import position_first_options
from combined_sink import SCENES, CombinedNeroOrcaSink

ZONE_XY = np.array([-0.58, -0.20])  # models/nero_orca_pick_scene.xml pick_place_zone
# wrap: all fingers around the cube (how operators grasp, works with down30 and down45);
# pinch: thumb + index, the other fingers curled away (works with down45 only).
GRASPS = {
    "wrap": ({"middle_mcp": -10, "middle_pip": 0, "ring_mcp": -10, "ring_pip": 0, "pinky_mcp": -10, "pinky_pip": 0,
              "index_mcp": -20, "index_pip": -10, "thumb_mcp": -20, "thumb_dip": 0, "thumb_abd": 40},
             {"index_mcp": 50, "index_pip": 55, "middle_mcp": 50, "middle_pip": 55, "ring_mcp": 50, "ring_pip": 55,
              "pinky_mcp": 50, "pinky_pip": 55, "thumb_mcp": 45, "thumb_dip": 40}),
    "pinch": ({"middle_mcp": 90, "middle_pip": 90, "ring_mcp": 90, "ring_pip": 90, "pinky_mcp": 90, "pinky_pip": 90,
               "index_mcp": -20, "index_pip": -10, "thumb_mcp": -20, "thumb_dip": 0, "thumb_abd": 40},
              {"index_mcp": 40, "index_pip": 45, "thumb_mcp": 45, "thumb_dip": 40}),
}


def main(home: str = "down30", grasp: str = "wrap") -> int:
    open_cmd, grip_cmd = GRASPS[grasp]
    sink = CombinedNeroOrcaSink(control_hz=15, show_viewer=False, nero_output="sim", orca_output="sim",
                                ik_target="wrist_axis", arm_ik_options=position_first_options(home),
                                scene_xml=SCENES["pick"])
    sink.connect()
    ik = sink._arm_ik
    ik.robot_frame_hold_s = 0.3
    m, d = sink._model, sink._data
    body = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
    cube = body("pick_cube")
    tips = [body("orca_right_T-DP_b7429e50"), body("orca_right_I-FingerTipAssembly_ec49c16c")]
    wrist_j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "orca_right_wrist")
    corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    local = []
    for b in tips:  # distal end of each tip body, in its frame
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b:
                rot = np.zeros(9)
                mujoco.mju_quat2Mat(rot, m.geom_quat[g])
                pts += list(m.geom_pos[g] + (corners * m.geom_aabb[g][3:] + m.geom_aabb[g][:3]) @ rot.reshape(3, 3).T)
        pts = np.array(pts)
        local.append(pts[np.argmax(np.linalg.norm(pts, axis=1))])

    def read():
        with sink._lock:
            pinch = np.mean([d.xpos[b] + d.xmat[b].reshape(3, 3) @ p for b, p in zip(tips, local)], axis=0)
            return pinch, d.xanchor[wrist_j].copy(), d.xpos[cube].copy()

    neutral = dict(sink.home_position().data)
    hand_open = {**neutral, **open_cmd}
    hand_grip = {**hand_open, **grip_cmd}
    actions: queue.Queue = queue.Queue(maxsize=8)
    stop = threading.Event()
    actions.put(OrcaJointPositions(neutral))
    loop = threading.Thread(target=sink.run_loop, args=(actions, stop), daemon=True)
    loop.start()
    origin, rest = np.array([-0.4, 0.1, 0.3]), ik._rest_ee.copy()
    goal = rest.copy()

    def hold(seconds: float, hand: dict) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            sink.update_robot_pose(origin + (goal - rest), None, 1)
            try:
                actions.put_nowait(OrcaJointPositions(hand))
            except queue.Full:
                pass
            time.sleep(0.01)

    try:
        hold(1.0, neutral)
        hold(2.0, hand_grip)  # close in the air: where thumb and index meet, relative to the wrist
        pinch, wrist, _ = read()
        closure = pinch - wrist
        hold(1.5, hand_open)
        start = read()[2]
        for lift in (0.08, 0.0):  # above the cube, then around it (closed loop on the sim hand)
            for _ in range(3):
                _, wrist, c = read()
                goal = goal + (c + [0.0, 0.0, lift] - (wrist + closure))
                hold(2.0, hand_open)
        hold(2.0, hand_grip)
        goal = goal + [0.0, 0.0, 0.12]
        hold(3.0, hand_grip)
        lifted = read()[2]
        goal = goal + np.r_[ZONE_XY - lifted[:2], 0.0]
        hold(4.0, hand_grip)
        goal = goal - [0.0, 0.0, 0.10]
        hold(3.0, hand_grip)
        hold(1.5, hand_open)
        goal = goal + [0.0, 0.0, 0.08]
        hold(2.0, neutral)
        placed = read()[2]
    finally:
        stop.set()
        loop.join(2.0)
        sink.close()
    rise = lifted[2] - start[2]
    off = float(np.linalg.norm(placed[:2] - ZONE_XY))
    ok = rise >= 0.08 and off <= 0.05 and placed[2] < 0.03
    print(f"lift {rise * 100:.1f} cm, placed {off * 100:.1f} cm from the zone centre at z {placed[2]:.3f}: "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
