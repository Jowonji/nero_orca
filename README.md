# nero_orca

Teleoperation and data collection for a **NERO 7-DoF arm** with an **ORCA right hand**, in MuJoCo
and on hardware. Inputs: VIVE Ultimate Tracker (arm), Rokoko Smartgloves (hand), or a webcam
(MediaPipe). Built as a Physical AI manipulation and data collection environment.

## Baseline 1: MuJoCo tracker + glove Pick & Place (2026-12-04)

The tracker on the distal forearm drives the arm, and the glove drives the ORCA wrist and fingers.
Everything runs in MuJoCo; this script cannot drive hardware.

```bash
cd ~/workspace/nero_orca
PY=../orca_teleop/.venv/bin/python
$PY -m tracker.sim_follow --position-first --scene pick --rokoko \
    --log datasets/tracker/<new_name>.npz      # never overwrites; use a new name each run
```

Keys go in **that terminal** (not the MuJoCo window). No Enter needed:

| Key | Action |
|---|---|
| `c` | clutch on/off: the arm holds and ignores the tracker; pressing `c` again resumes from where the arm is |
| `r` | recenter: keep the arm where it is and use the hand's current place as the new reference |
| `h` | home: the arm returns slowly, then re-anchors |
| `o` | put the cube back |

Settings (all defaults of `--position-first`):

| Part | Setting |
|---|---|
| Arm IK | 6-DoF damped least squares, target = ORCA wrist joint axis (`wrist_axis`), so the ORCA wrist angle never moves the arm |
| Arm orientation | hand held at the `down30` home (30 deg below level); rotation gain 0. `--hand-home down45` and `--rot-*` are available |
| Arm position | tracker motion relative to the anchor, 1:1; box around the home x -12..+15, y +-25, z -25..+10 cm |
| Speed limits | EE 0.5 m/s; joints 1.5 rad/s (sim only, see Limits) |
| Reach guard | steps the IK cannot meet (5 mm / 2 deg, 5 deg from joint limits) are bisected and slid along the edge, never commanded |
| Table guard | table at z = 0 (robot base plane); fingers may touch it (down to -5 mm), arm, palm and hand structure keep 1 cm. Uses the live hand state and the actual (sagging) arm |
| ORCA wrist | glove hand vs tracker forearm flexion, gravity-referenced; deadband 10 deg, gain 0.6, flexion cap +20 deg, 120 deg/s |
| ORCA fingers | existing Rokoko retargeter (smoothing 0.8, 30 deg step cap) |
| Pick scene | `models/nero_orca_pick_scene.xml`: table, one 5 cm 60 g cube, place zone; grasping by contact and friction only |
| Control | 15 Hz command, MuJoCo 2 ms implicitfast |

Self-checks without any device:

```bash
$PY -W error::ResourceWarning -m unittest discover -s tests -t .   # 105 tests
$PY sim_pick_check.py down30 wrap        # scripted grasp, lift and place: PASS
```

## Environment

| Item | Version or setting |
|---|---|
| OS | Ubuntu 24.04 |
| Python | 3.12, venv `../orca_teleop/.venv` (MuJoCo 3.6.0, NumPy 2.3, SciPy 1.17, orca_core 0.2.1, pyAgxArm 1.0.0) |
| Tracker | VIVE Hub for Linux (v1.0.3 beta); `tracker_server` socket `/tmp/vut.sock`. Calibration `tracker.calibrate` (pivot, yaw, forearm) |
| Glove | Rokoko Studio, UDP JSON v3, 30 Hz, to port 14043 of this machine |
| Hand model | `ORCAHAND_DESCRIPTION_DIR` or `~/workspace/orcahand_description` (retargeting URDF) |

Check the tracker with `$PY -m tracker.listen --seconds 3`.

## Other entry points

| Script | Purpose |
|---|---|
| `teleop.py` | webcam or glove teleop, `--nero-output` / `--orca-output` `sim`, `shadow` or `real` |
| `record_dataset.py`, `record_pick.sh` | LeRobot recording (webcam / glove sources) |
| `mirror_real.py` | read-only mirror of the real arm and hand in MuJoCo |
| `tracker/calibrate.py` | tracker-to-robot-base and forearm calibration |
| `combined_sink.py --check` | sim plus fake-hardware self-checks |

## Limits of baseline 1

- MuJoCo only. The tracker + glove path has never driven hardware.
- Sim actuators sag: the arm hangs about 2.5 cm (1-2 deg at J2/J4/J6) and the ORCA wrist about 4 deg
  under gravity. Gains and gravity compensation are unchanged pending review.
- ORCA finger force is weak in sim (force range +-1). Multi-finger grasps work; a thumb-index pinch only with `down45`.
- The 1.5 rad/s joint cap is above the real NERO cap (0.6 rad/s).
- The table height is assumed to be the robot base plane.
- Mount leakage: about 20% of forearm motion shows up as wrist flexion. Strong forearm roll holds the wrist.
- Recording is a per-tick `.npz`, not yet a LeRobot dataset.

## Safety

Hardware output (`real`) only after explicit approval, with the emergency stop in reach. See
`hardware.py` for the real-mode guards: joint limits, 0.6 rad/s, a 20 deg tracking-error hold and
stale-feedback hold.
