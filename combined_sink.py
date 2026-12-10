#!/usr/bin/env python3
"""Recordable sink: Nero wrist-position IK + Orca finger teleop, in sim or on hardware.

The webcam retargeter still emits ``OrcaJointPositions`` for the fingers. MediaPipe
also streams the wrist position (image x, y, palm width [+ RGB-D X, Y, Z]); this
sink maps that delta to a carpals target around the rest EE (or the pick-and-place
home, ``pick_place=True``) and solves damped least-squares IK for Nero. Quest/Manus
frames have no wrist position, so the arm stays at rest. Dataset vector:

    concat([nero_1..7, orca wrist + 16 fingers])

The Orca wrist ignores the retargeter: 0 deg by default; in pick-and-place mode it
follows the operator's hand tilt computed by ``arm_ik`` from the MediaPipe landmarks.
Units in the dataset are degrees, matching the existing orca_teleop LeRobot schema.

Each device has an output mode (see ``hardware.py``): ``sim`` runs MuJoCo physics,
``shadow`` reads the real joints and shows the command as a translucent ghost,
``real`` also sends the command. With any hardware device the MuJoCo state mirrors
real feedback, so the viewer and the recorded frontal render show the real robot.
The viewer runs on its own thread with its own ``MjData`` and never blocks control.

    python combined_sink.py --check
"""

from __future__ import annotations

import argparse
import logging
import math
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import orca_core
from orca_core import OrcaHandConfig, OrcaJointPositions

from arm_ik import PICK_ORCA_WRIST_DEG, NeroArmIK, WristPosition, WristPositionMirror
from hardware import (
    NERO_DEFAULT_SPEED_PERCENT,
    NERO_MAX_JOINT_SPEED,
    FakeNero,
    FakeOrca,
    NeroDevice,
    NeroOutput,
    OrcaCoreHand,
    OrcaDevice,
    OrcaOutput,
    PyAgxNero,
    ReadOnlyAgxNero,
    ReadOnlyOrcaHand,
    format_orca_issue,
)
from limits import REST_QPOS, apply_rest_pose, nero_ctrl, step_nero
from orca_teleop.cameras import CameraManager, OpenCVCameraConfig
from orca_teleop.pipeline import _SHUTDOWN, RecordableSink, SinkObservation
from orca_teleop.sim import SimCameraConfig, _sim_joint_to_config_id
from orca_teleop.utils import RateTicker

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
SCENE_XML = ROOT / "models" / "nero_orca_scene.xml"
PICK_SCENE_XML = ROOT / "models" / "nero_orca_pick_scene.xml"  # + table and a 5 cm cube
SCENES = {"default": SCENE_XML, "pick": PICK_SCENE_XML}

NERO_JOINT_IDS = [f"nero_joint{i}" for i in range(1, 8)]
HAND_PREFIX = "orca_right_"
MAX_SUBSTEPS = 50
RECORD_WIDTH = 320
RECORD_HEIGHT = 240
VIEWER_HZ = 15.0
IDLE_REFRESH_S = 0.15  # hardware mirror refresh when no teleop command arrives
VIEWER_WINDOW_TITLE = "nero_orca_view"  # MJCF model name; wmctrl matches it case-insensitively
VIEWER_PLACE_TIMEOUT_S = 5.0
VIEWER_LEFT_X = 680  # right of the 640 px webcam preview at x=20 (orca_teleop publisher)
GHOST_RGBA = np.array([0.2, 0.8, 1.0, 0.25], dtype=np.float32)
HOME_HAND_STEPS = 50


class HandFeedbackInvalid(RuntimeError):
    """Strict hand feedback: the hardware Orca reading at connect is not a complete, valid pose."""


def _orca_core_config_path(hand: str = "right") -> Path:
    # orca_core releases differ: orcahand-right (newer) vs orcahand_right (pinned in uv.lock).
    names = [f"orcahand-{hand}", f"orcahand_{hand}"]
    roots = [
        Path(orca_core.__file__).resolve().parent / "models" / "v2",
        ROOT.parent / "orca_core" / "orca_core" / "models" / "v2",
    ]
    candidates = [root / name / "config.yaml" for root in roots for name in names]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "missing orca_core hand config; looked in:\n  " + "\n  ".join(str(p) for p in candidates)
    )


def _actuator_core_name(mj_joint_name: str) -> str:
    name = mj_joint_name
    if name.startswith(HAND_PREFIX):
        name = name[len(HAND_PREFIX) :]
    if name.endswith("_actuator"):
        name = name[: -len("_actuator")]
    return name


def _frame_robot(mujoco: Any, model: Any, data: Any, cam: Any) -> None:
    """Point a free camera at the robot's current bounding box so it fills the view."""
    mujoco.mj_forward(model, data)
    keep = model.geom_type != int(mujoco.mjtGeom.mjGEOM_PLANE)
    centers = data.geom_xpos[keep]
    radii = model.geom_rbound[keep][:, None]
    lo = (centers - radii).min(axis=0)
    hi = (centers + radii).max(axis=0)
    radius = 0.5 * float(np.linalg.norm(hi - lo))
    half_fovy = math.radians(float(model.vis.global_.fovy)) / 2.0
    cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    cam.lookat[:] = (lo + hi) / 2.0
    cam.distance = 1.1 * radius / math.sin(half_fovy)
    cam.azimuth = 140.0
    cam.elevation = -20.0


def _place_viewer_right() -> None:
    """Fill the screen right of the webcam preview with the MuJoCo viewer.

    ``launch_passive`` has no window-position option, so this uses ``wmctrl`` (X11) once the
    window appears. Best effort: without wmctrl or on Wayland the window stays where it opened.
    """
    if shutil.which("wmctrl") is None:
        logger.warning("wmctrl not found (sudo apt install wmctrl); MuJoCo viewer left unplaced")
        return
    try:
        desktop = subprocess.run(["wmctrl", "-d"], capture_output=True, text=True, timeout=2)
        width, height = (int(v) for v in desktop.stdout.split()[3].split("x"))  # "DG: WxH"
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        width, height = 1920, 1080
    deadline = time.monotonic() + VIEWER_PLACE_TIMEOUT_S
    while time.monotonic() < deadline:
        listing = subprocess.run(["wmctrl", "-l"], capture_output=True, text=True, timeout=2)
        if VIEWER_WINDOW_TITLE in listing.stdout.lower():
            break
        time.sleep(0.2)
    else:
        logger.warning("MuJoCo viewer window not found; left unplaced")
        return
    for args in (
        ["-b", "remove,maximized_vert,maximized_horz"],
        ["-e", f"0,{VIEWER_LEFT_X},40,{width - VIEWER_LEFT_X - 20},{height - 100}"],
    ):
        subprocess.run(["wmctrl", "-r", VIEWER_WINDOW_TITLE, *args], timeout=2)


class CombinedNeroOrcaSink(RecordableSink):
    """Drive ``nero_orca_scene.xml`` and optionally the real Nero arm / Orca hand."""

    def __init__(
        self,
        scene_xml: Path | None = None,
        camera_config: SimCameraConfig | None = None,
        camera_configs: list[OpenCVCameraConfig] | None = None,
        control_hz: float = 15.0,
        show_viewer: bool = True,
        nero_output: str = "sim",
        orca_output: str = "sim",
        nero_can: str = "can0",
        nero_speed_percent: int = NERO_DEFAULT_SPEED_PERCENT,
        orca_model_path: str | None = None,
        nero_device: NeroDevice | None = None,
        orca_device: OrcaDevice | None = None,
        mirror_lateral: bool = False,
        pick_place: bool = False,
        pick_pitch_deg: float | None = None,
        track_orientation: bool = False,
        ik_target: str = "carpals",
        arm_ik_options: dict | None = None,
        home_on_connect: bool = True,
        kinematic_hand_mirror: bool = False,
        hand_before_arm: bool = False,
        strict_hand_feedback: bool = False,
        command_hand_table_guard: bool = False,
    ) -> None:
        """``arm_ik_options``: extra ``NeroArmIK`` keyword arguments (rotation shaping, workspace,
        reach guard, speed limits; e.g. ``arm_ik.position_first_options()``), which may also set
        ``track_orientation`` / ``pick_pitch_deg``.
        ``home_on_connect=False``: ``connect`` never moves the arm; with a hardware Nero the command
        starts at the arm's own joint feedback (no feedback → ``connect`` fails).
        ``kinematic_hand_mirror``: with a hardware Orca, the mirror's hand joints are set to the hand
        feedback (like the arm) instead of following it through physics, so the arm IK's table guard
        sees the real hand pose. Shadow devices default to the SDK-level read-only drivers.
        ``hand_before_arm``: connect a hardware Orca first and require a complete, finite first
        reading before the Nero is connected (and, in real mode, enabled); the legacy order is
        Nero first.
        ``strict_hand_feedback`` (read-only mirror): a hardware Orca reading must be complete and valid
        or it is never shown as the real hand. ``connect`` raises ``HandFeedbackInvalid`` before the
        viewer opens (no default hand pose on screen); a later invalid reading (any joint: failed read,
        out of range) is not applied to the mirror, stops the viewer and sets ``hand_feedback_error``.
        ``command_hand_table_guard`` (needs the arm IK's table guard): the commanded hand (fingers and
        wrist, as the ghost shows it) joins the table check. Each arm step is also checked with the
        hand command in force, and a new hand command that would take the hand below the clearance,
        lower than the one in force, is not taken: the hand command in force is kept (ghost, sent
        command, ``_last_hand``) until a command that keeps the clearance (or does not go lower)
        arrives. The real-feedback check is unchanged. Off: the legacy behaviour (sim Baseline)."""
        self._scene_xml = Path(scene_xml) if scene_xml is not None else SCENE_XML
        self._camera_config = camera_config or SimCameraConfig(
            name="frontal", width=RECORD_WIDTH, height=RECORD_HEIGHT, shadows=False
        )
        self._cameras = CameraManager(camera_configs or [])
        self._control_hz = float(control_hz)
        self._show_viewer = bool(show_viewer)
        self._mirror_lateral = bool(mirror_lateral)
        self._pick_place = bool(pick_place)
        self._pick_pitch_deg = None if pick_pitch_deg is None else float(pick_pitch_deg)
        self._track_orientation = bool(track_orientation)
        self._ik_target = str(ik_target)
        self._arm_ik_options = dict(arm_ik_options or {})
        self._home_on_connect = bool(home_on_connect)
        self._kinematic_hand = bool(kinematic_hand_mirror)
        self._hand_before_arm = bool(hand_before_arm)
        self._strict_hand = bool(strict_hand_feedback)
        self._command_hand_guard = bool(command_hand_table_guard)
        self._hand_target: OrcaJointPositions | None = None  # hand command in force (guard on), wrist incl.
        self._hand_target_sent = False  # _hand_target is a hand command taken for sending (not the mirror)
        self.hand_table_held = False  # the last dispatch kept the hand command in force (table)
        self.hand_table_holds = 0  # dispatches that did so
        self.hand_feedback_error: str | None = None  # strict mode: why the mirror stopped
        self.hand_send_enabled = True  # False: Orca commands are not sent (the mirror still follows)
        self.hand_close_incomplete: str | None = None  # close(): why the Orca was not released
        self._orca_wrist_override: float | None = None
        self._home_q = np.array(REST_QPOS, dtype=np.float64)
        if nero_output != "sim" and nero_device is None:
            nero_device = (ReadOnlyAgxNero if nero_output == "shadow" else PyAgxNero)(channel=nero_can)
        if orca_output != "sim" and orca_device is None:
            # Default to the same v2 config the combined MJCF is built from (orca_core's
            # own default may be v1, whose joint ids do not match the model).
            orca_cls = ReadOnlyOrcaHand if orca_output == "shadow" else OrcaCoreHand
            orca_device = orca_cls(orca_model_path or str(_orca_core_config_path("right")))
        self._nero = NeroOutput(nero_output, nero_device, nero_speed_percent)
        self._orca = OrcaOutput(orca_output, orca_device)
        self._lock = threading.RLock()
        self._close_lock = threading.Lock()  # one close() at a time; each stage runs once
        self._opened = False  # connect() started: close() has something to release
        self._periph_closed = False
        self._nero_closed = False
        self._model: Any = None
        self._data: Any = None
        self._renderer: Any = None
        self._record_camera: Any = None
        self._viewer: Any = None  # kept until close() so the window is always closed exactly once
        self._viewer_ended = False  # the window was closed by the user or its loop stopped on an error
        self.viewer_error: BaseException | None = None  # viewer-thread exception, for the main thread
        self._viewer_data: Any = None
        self._ghost_data: Any = None
        self._viewer_thread: threading.Thread | None = None
        self._viewer_stop = threading.Event()
        self._hand_config: Any = None
        self._retarget_model_path: str | None = None
        self._orca_joint_ids: list[str] = []
        self._orca_qpos_adr: dict[str, int] = {}
        self._orca_jnt_id: dict[str, int] = {}
        self._orca_act_id: dict[str, int] = {}
        self._nero_act_id: list[int] = []
        self._nero_qpos_adr: list[int] = []
        self._nero_dof_adr: list[int] = []
        self._dataset_joint_ids: list[str] = []
        self._last_hand: OrcaJointPositions | None = None
        self._last_step_time: float | None = None
        self._timestep = 0.002
        self._wrist_positions = WristPositionMirror()
        self._arm_ik: NeroArmIK | None = None
        self._nero_cmd = np.array(REST_QPOS, dtype=np.float64)

    @property
    def uses_hardware(self) -> bool:
        return self._nero.hardware or self._orca.hardware

    @property
    def output_modes(self) -> dict[str, str]:
        return {"nero": self._nero.mode, "orca": self._orca.mode}

    def stop_hand_output(self, reason: str, wait: bool = True) -> bool:
        """Latch the Orca command output closed (stop, fault): see ``OrcaOutput.block_sends``."""
        return self._orca.block_sends(reason, wait=wait)

    @property
    def hand_output_stopped(self) -> str | None:
        return self._orca.send_blocked

    @property
    def hand_send_counts(self) -> dict:
        return {**self._orca.send_counts, "blocked": self._orca.send_blocked}

    def set_orca_sample_callback(self, callback) -> bool:
        """Call ``callback(sample)`` after every hardware Orca reading (read-only driver: 17-axis
        evidence, ``hardware.orca_sample``). False if the Orca device does not provide samples."""
        device = self._orca._device
        if device is None or not hasattr(device, "on_sample"):
            return False
        device.on_sample = callback
        return True

    @property
    def orca_readback_issues(self) -> dict[str, dict]:
        """Joints of the last hardware Orca reading that are not a valid pose (read-only driver)."""
        return self._orca.readback_issues

    def connect(self) -> None:
        import mujoco

        if not self._scene_xml.exists():
            raise FileNotFoundError(f"run attach_orca.py first: missing {self._scene_xml}")

        model = mujoco.MjModel.from_xml_path(str(self._scene_xml))
        data = mujoco.MjData(model)
        self._model = model
        self._data = data
        self._opened = True
        self._timestep = float(model.opt.timestep)

        if self._orca.hardware:
            # The physical hand's own config (port, calibration) also drives retargeting.
            self._hand_config = self._orca.config
            self._retarget_model_path = str(self._hand_config.config_path)
        else:
            cfg_path = _orca_core_config_path("right")
            self._retarget_model_path = str(cfg_path)
            self._hand_config = OrcaHandConfig.from_config_path(config_path=str(cfg_path))
        OrcaJointPositions.register_joint_names(self._hand_config.joint_ids)
        self._map_actuators(mujoco, model)

        self._wrist_positions.reset()
        ik_kwargs = {
            "mirror_lateral": self._mirror_lateral,
            "pick_place": self._pick_place,
            "pick_pitch_deg": self._pick_pitch_deg,
            "track_orientation": self._track_orientation,
            "ik_target": self._ik_target,
        }
        ik_kwargs.update(self._arm_ik_options)
        self._arm_ik = NeroArmIK(model, **ik_kwargs)
        self._home_q = self._arm_ik.home_q
        apply_rest_pose(model, data, self._home_q)
        self._arm_ik.capture_rest_ee(data)
        self._nero_cmd = self._home_q.copy()
        self._last_hand = self.home_position()
        self._hand_target, self._hand_target_sent = None, False
        if self._command_hand_guard and getattr(self._arm_ik, "_table", None) is None:
            raise ValueError("command_hand_table_guard needs the arm IK's table guard")
        self._arm_ik.home_table_guard = self._command_hand_guard

        if self._hand_before_arm:
            self._orca.connect()
            if self._orca.hardware:
                deg = self._orca.deg or {}
                bad = [j for j in self._orca_joint_ids
                       if deg.get(j) is None or not math.isfinite(float(deg[j]))]
                if bad:
                    raise RuntimeError(f"no complete Orca feedback at connect (missing/NaN: {bad}): Nero not connected")
            self._nero.connect()
        else:
            self._nero.connect()
            self._orca.connect()
        if self._strict_hand:
            problem = self._hand_feedback_problem()
            if problem:  # before _settle / the viewer: nothing has drawn the hand yet
                raise HandFeedbackInvalid(f"Orca readback INVALID at connect: {problem}")
        if self._home_on_connect:
            self._nero.move_home(self._home_q)
        elif self._nero.hardware:
            self._adopt_nero_feedback()
        self._settle(0.5)

        self._renderer = mujoco.Renderer(
            model,
            height=self._camera_config.height,
            width=self._camera_config.width,
        )
        if not self._camera_config.shadows:
            flags = self._renderer.scene.flags
            flags[int(mujoco.mjtRndFlag.mjRND_SHADOW)] = 0
            flags[int(mujoco.mjtRndFlag.mjRND_REFLECTION)] = 0
        self._record_camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, self._record_camera)
        self._record_camera.lookat[:] = [0.0, 0.0, 0.45]
        self._record_camera.distance = 1.6
        self._record_camera.azimuth = 140.0
        self._record_camera.elevation = -20.0

        if self._camera_config.name in self._cameras.names:
            raise ValueError(
                f"Real camera name {self._camera_config.name!r} collides with the sim "
                "render camera name; rename it so both observations get distinct keys."
            )
        self._cameras.open()
        self._cameras.ensure_live()
        self._last_step_time = time.perf_counter()
        self._open_viewer(mujoco, model)
        logger.info(
            "Combined sink connected: xml=%s dataset_dofs=%d dt=%.4fs cameras=%s "
            "viewer=%s nero=%s orca=%s",
            self._scene_xml,
            len(self._dataset_joint_ids),
            self._timestep,
            self.camera_shapes,
            self._viewer is not None,
            self._nero.mode,
            self._orca.mode,
        )

    def _adopt_nero_feedback(self) -> None:
        """Start from where the real arm is: command = feedback, IK target = its pose (no home move)."""
        import mujoco

        q = self._nero.refresh()
        if q is None or not self._nero.feedback_fresh():
            raise RuntimeError("no fresh Nero joint feedback: refusing to start without the arm's pose")
        with self._lock:
            for adr, v in zip(self._nero_qpos_adr, q):
                self._data.qpos[adr] = v
            mujoco.mj_forward(self._model, self._data)
            self._arm_ik.adopt_pose(self._data, q)
            self._nero_cmd = np.array(q, dtype=np.float64)
        logger.info("Nero start pose taken from feedback (no home move): %s deg",
                    np.round(np.degrees(q), 1).tolist())

    # ------------------------------------------------------------------ viewer

    def _open_viewer(self, mujoco: Any, model: Any) -> None:
        if not self._show_viewer:
            return
        try:
            from mujoco import viewer

            self._viewer_data = mujoco.MjData(model)
            self._ghost_data = mujoco.MjData(model)
            self._copy_view_state()
            # Side panels hidden so the robot gets the space; Tab / Shift+Tab toggle them.
            vis = viewer.launch_passive(
                model, self._viewer_data, show_left_ui=False, show_right_ui=False
            )
            with vis.lock():
                _frame_robot(mujoco, model, self._viewer_data, vis.cam)
            vis.user_scn.flags[int(mujoco.mjtRndFlag.mjRND_SHADOW)] = 0
            vis.user_scn.flags[int(mujoco.mjtRndFlag.mjRND_REFLECTION)] = 0
            vis.sync()
            self._viewer = vis
            self._viewer_ended = False
            self.viewer_error = None
            logger.info(
                "MuJoCo 창 제목: Nero_orca_view  (%s)",
                "실물 상태 + 반투명 명령 고스트" if self.uses_hardware else "시뮬 상태",
            )
        except Exception:
            logger.exception("MuJoCo viewer failed to open; continuing without it")
            self._viewer = None
            return
        self._viewer_stop.clear()
        self._viewer_thread = threading.Thread(
            target=self._viewer_loop, name="mujoco-viewer", daemon=True
        )
        self._viewer_thread.start()
        threading.Thread(target=_place_viewer_right, name="viewer-place", daemon=True).start()

    def _copy_view_state(self) -> None:
        """Snapshot state (and command ghost) into the viewer-owned MjData copies."""
        assert self._data is not None
        with self._lock:
            self._viewer_data.qpos[:] = self._data.qpos
            self._ghost_data.qpos[:] = self._data.qpos
            for adr, q in zip(self._nero_qpos_adr, self._nero_cmd):
                self._ghost_data.qpos[adr] = q
            hand = self._last_hand.data if self._last_hand is not None else {}
            for jid, adr in self._orca_qpos_adr.items():
                deg = self._wrist_deg() if jid == "wrist" else float(hand.get(jid) or 0.0)
                self._ghost_data.qpos[adr] = math.radians(deg)

    def _viewer_loop(self) -> None:
        import mujoco

        opt = mujoco.MjvOption()
        pert = mujoco.MjvPerturb()
        catmask = int(mujoco.mjtCatBit.mjCAT_DYNAMIC)
        period = 1.0 / VIEWER_HZ
        while not self._viewer_stop.is_set():
            vis = self._viewer
            if vis is None:
                return
            t0 = time.perf_counter()
            try:
                if not vis.is_running():
                    self._viewer_ended = True  # closed by the user; close() still releases it
                    return
                if self.uses_hardware and self._last_step_time is not None:
                    if t0 - self._last_step_time > IDLE_REFRESH_S:
                        self.refresh()
                if self.hand_feedback_error is not None or self._viewer_stop.is_set():
                    return  # strict hand feedback failed: no further frame is drawn
                self._copy_view_state()
                with vis.lock():
                    mujoco.mj_forward(self._model, self._viewer_data)
                    scn = vis.user_scn
                    scn.ngeom = 0
                    if self.uses_hardware:
                        mujoco.mj_forward(self._model, self._ghost_data)
                        mujoco.mjv_addGeoms(
                            self._model, self._ghost_data, opt, pert, catmask, scn
                        )
                        for i in range(scn.ngeom):
                            scn.geoms[i].rgba[:] = GHOST_RGBA
                vis.sync()
            except Exception as exc:
                # e.g. the idle hardware refresh failed: no further frame; the error goes to the main
                # thread (``viewer_error``) and close() releases viewer, CAN and serial port once each
                logger.exception("MuJoCo viewer update failed; stopping the viewer")
                self._orca.block_sends(f"viewer error: {exc!r}", wait=False)  # before viewer_error is visible
                self.viewer_error = exc
                self._viewer_ended = True
                self._viewer_stop.set()
                return
            self._viewer_stop.wait(max(0.0, period - (time.perf_counter() - t0)))

    @property
    def viewer_running(self) -> bool:
        return self._viewer is not None and not self._viewer_ended

    # ------------------------------------------------------------------ mapping

    def _map_actuators(self, mujoco: Any, model: Any) -> None:
        valid = set(self._hand_config.joint_ids)
        orca_ids: list[str] = []
        unmapped: list[str] = []
        for i in range(model.nu):
            name = model.actuator(i).name
            if name.startswith("nero_"):
                continue
            jnt_id = int(model.actuator_trnid[i, 0])
            mj_joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id) or ""
            config_id = _sim_joint_to_config_id(_actuator_core_name(mj_joint), valid)
            if config_id is None:
                unmapped.append(name)
                continue
            orca_ids.append(config_id)
            self._orca_act_id[config_id] = i
            self._orca_qpos_adr[config_id] = int(model.jnt_qposadr[jnt_id])
            self._orca_jnt_id[config_id] = jnt_id

        if unmapped:
            raise ValueError(f"combined-model Orca actuators have no orca_core id: {unmapped}")
        if set(orca_ids) != valid or len(set(orca_ids)) != len(orca_ids):
            raise ValueError(
                f"Orca actuator map is not 1:1 with orca_core. "
                f"Mapped {sorted(orca_ids)} vs config {sorted(valid)}"
            )
        # Dataset order: Nero 7, then orca_core joint_ids (wrist first).
        self._orca_joint_ids = list(self._hand_config.joint_ids)
        self._nero_act_id = []
        self._nero_qpos_adr = []
        self._nero_dof_adr = []
        for spec_name in NERO_JOINT_IDS:
            act_name = f"{spec_name}_act"
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, spec_name.replace("nero_", ""))
            if aid < 0 or jid < 0:
                raise RuntimeError(f"missing Nero actuator/joint for {spec_name}")
            self._nero_act_id.append(aid)
            self._nero_qpos_adr.append(int(model.jnt_qposadr[jid]))
            self._nero_dof_adr.append(int(model.jnt_dofadr[jid]))
        self._dataset_joint_ids = NERO_JOINT_IDS + self._orca_joint_ids

    # ------------------------------------------------------------------ sink API

    @property
    def joint_ids(self) -> list[str]:
        return list(self._dataset_joint_ids)

    @property
    def retarget_model_path(self) -> str | None:
        return self._retarget_model_path

    @property
    def camera_shapes(self) -> dict[str, tuple[int, int, int]]:
        return {
            self._camera_config.name: (
                self._camera_config.height,
                self._camera_config.width,
                3,
            ),
            **self._cameras.shapes,
        }

    def home_position(self) -> OrcaJointPositions:
        assert self._hand_config is not None
        positions = dict(self._hand_config.neutral_position)
        positions["wrist"] = PICK_ORCA_WRIST_DEG if self._pick_place else 0.0
        return OrcaJointPositions(positions)

    def _wrist_deg(self) -> float:
        """Orca wrist command in force (deg): with the command-hand table guard, the wrist of the
        accepted hand command; otherwise the wrist input (``_wrist_input_deg``)."""
        target = self._hand_target
        if target is not None:
            return float(target.data["wrist"])
        return self._wrist_input_deg()

    def _wrist_input_deg(self) -> float:
        """Orca wrist input (deg): ``set_orca_wrist``'s value when set (tracker mode), else the
        arm IK's teleop wrist in pick mode, else 0."""
        override = self._orca_wrist_override
        if override is not None:
            return override
        return self._arm_ik.wrist_deg if self._arm_ik is not None else 0.0

    def set_orca_wrist(self, deg: float | None) -> None:
        """Drive the Orca wrist directly (deg, e.g. glove hand vs tracker forearm); ``None``
        returns it to the default (pick-mode tilt or 0). The caller clamps and rate-limits."""
        self._orca_wrist_override = None if deg is None else float(deg)

    def update_wrist_position(self, landmarks: object) -> None:
        self._wrist_positions.update_from_landmarks(landmarks)

    def update_hand_pitch(self, pitch: float) -> None:
        """Hand tilt without a wrist position (glove): Orca wrist follows it in pick mode."""
        self._wrist_positions.update_hand_pitch(pitch)

    def set_arm_input_scale(self, scale: float) -> None:
        """m of EE motion per m of metric wrist input (default arm_ik.METRIC_SCALE)."""
        assert self._arm_ik is not None, "connect() first"
        with self._lock:
            self._arm_ik.metric_scale = float(scale)

    def update_hand_pose(
        self,
        palm_xyz: np.ndarray,
        pitch: float | None = None,
        hand_rot: np.ndarray | None = None,
    ) -> None:
        """Metric wrist position (camera convention, m) + tilt (+ 3x3 orientation for the
        6-DoF arm mode), e.g. from the glove: the arm follows it through the same RGB-D path
        as the depth camera."""
        self._wrist_positions.update_metric(palm_xyz, pitch, hand_rot)

    def update_robot_pose(self, xyz_base: np.ndarray, rot_base: np.ndarray | None, epoch: int) -> None:
        """Wrist pose already in the Nero base frame (calibrated tracker): no camera mapping or
        metric_scale; a new ``epoch`` re-anchors the arm (``arm_ik`` robot-frame input)."""
        self._wrist_positions.update_robot_pose(xyz_base, rot_base, epoch)

    def invalidate_arm_input(self) -> None:
        """No valid arm input right now: hold, re-anchor on the next valid sample."""
        self._wrist_positions.invalidate()

    def set_robot_frame_scale(self, scale: float) -> None:
        assert self._arm_ik is not None, "connect() first"
        with self._lock:
            self._arm_ik.robot_frame_scale = float(scale)

    @property
    def arm_holding(self) -> bool:
        return self._arm_ik is None or self._arm_ik.holding

    def recenter_arm(self) -> None:
        """Keep the arm where it is; the next arm input sample becomes the new reference."""
        assert self._arm_ik is not None, "connect() first"
        with self._lock:
            self._arm_ik.recenter()

    def set_arm_clutch(self, engaged: bool) -> None:
        """Disengaged: the arm holds and ignores its input; engaging re-anchors without a jump."""
        assert self._arm_ik is not None, "connect() first"
        with self._lock:
            self._arm_ik.set_clutch(engaged)

    def home_arm(self) -> None:
        """Return the arm to its home pose through the control loop (joint space, rate-limited;
        unlike ``go_home``, which jumps the sim / blocks on hardware)."""
        assert self._arm_ik is not None, "connect() first"
        with self._lock:
            self._arm_ik.start_home()

    def reset_scene_objects(self) -> None:
        """Put free bodies (scene objects, e.g. the pick cube) back to their model pose, at rest."""
        import mujoco

        assert self._model is not None and self._data is not None
        m = self._model
        with self._lock:
            for j in range(m.njnt):
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    qa, va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
                    self._data.qpos[qa:qa + 7] = m.qpos0[qa:qa + 7]
                    self._data.qvel[va:va + 6] = 0.0
            mujoco.mj_forward(m, self._data)

    def go_home(self) -> None:
        assert self._model is not None and self._data is not None
        with self._lock:
            self._wrist_positions.reset()
            self._last_hand = self.home_position()
            self._hand_target, self._hand_target_sent = None, False
            if self._command_hand_guard:  # the home hand is sent below: it is the command in force
                self._hand_target, self._hand_target_sent = self._hand_command(self._last_hand), True
            self._nero_cmd = self._home_q.copy()
            if not self._nero.hardware:
                apply_rest_pose(self._model, self._data, self._home_q)
        # Blocking hardware moves stay outside the lock so the viewer keeps mirroring.
        self._orca.send(self._hand_command(self._last_hand), num_steps=HOME_HAND_STEPS)
        self._nero.move_home(self._home_q)
        with self._lock:
            if self._arm_ik is not None:
                q_save = np.array(self._data.qpos, dtype=np.float64)
                self._arm_ik.capture_rest_ee(self._data)
                self._data.qpos[:] = q_save
            self._settle(0.5)

    def dataset_action(self, hand_action: OrcaJointPositions) -> np.ndarray:
        """24-DoF command for LeRobot: Nero IK cmd (deg) + Orca command (deg)."""
        nero = np.rad2deg(np.asarray(self._nero_cmd, dtype=np.float64))
        orca = np.empty(len(self._orca_joint_ids), dtype=np.float64)
        for i, jid in enumerate(self._orca_joint_ids):
            if jid == "wrist":
                orca[i] = self._wrist_deg()
            else:
                orca[i] = float(hand_action.data.get(jid, 0.0))
        return np.concatenate([nero, orca]).astype(np.float32)

    def get_observation(self) -> SinkObservation:
        with self._lock:
            return SinkObservation(
                joint_state=self._read_joint_state(),
                images={self._camera_config.name: self._render(), **self._cameras.capture()},
            )

    def joint_state(self) -> np.ndarray:
        """Dataset-ordered joint state (deg) without rendering."""
        with self._lock:
            return self._read_joint_state()

    def _read_joint_state(self) -> np.ndarray:
        """Hardware joints come from the device feedback itself, not the MuJoCo mirror: the
        mirror's hand is driven through ctrl and stops at the MJCF joint ranges, which are
        narrower than the real hand's (e.g. MCP -24.4 deg in the model vs -60 deg real)."""
        assert self._data is not None
        nero_q = self._nero.q
        if not self._nero.hardware or nero_q is None:
            nero_q = np.array([float(self._data.qpos[adr]) for adr in self._nero_qpos_adr])
        nero = np.rad2deg(np.asarray(nero_q, dtype=np.float64))
        hand = self._orca.deg if self._orca.hardware else None
        orca = np.array(
            [
                float(hand[jid])
                if hand is not None and hand.get(jid) is not None
                else math.degrees(float(self._data.qpos[self._orca_qpos_adr[jid]]))
                for jid in self._orca_joint_ids
            ],
            dtype=np.float64,
        )
        return np.concatenate([nero, orca]).astype(np.float32)

    def _render(self) -> np.ndarray:
        assert self._renderer is not None and self._record_camera is not None
        self._renderer.update_scene(self._data, camera=self._record_camera)
        return np.asarray(self._renderer.render(), dtype=np.uint8)

    # ------------------------------------------------------------------ control

    def _hand_command(self, action: OrcaJointPositions) -> OrcaJointPositions:
        positions = dict(action.data)
        positions["wrist"] = self._wrist_input_deg()
        return OrcaJointPositions(positions)

    def _hand_qpos(self, command: OrcaJointPositions) -> dict[int, float]:
        """Model Orca joints (qpos address -> rad) of a hand command, set as the ghost sets them."""
        data = command.data
        return {adr: math.radians(float(data.get(jid) or 0.0)) for jid, adr in self._orca_qpos_adr.items()}

    def _command_hand_in_force(self) -> OrcaJointPositions:
        """The hand command the hand is held at: the last one taken for sending; with the guard and
        none taken yet, the hand stays where it is (the mirror: hardware feedback / sim state)."""
        if self._hand_target is not None and self._hand_target_sent:
            return self._hand_target
        if self._command_hand_guard:
            assert self._data is not None
            return OrcaJointPositions({jid: math.degrees(float(self._data.qpos[adr]))
                                       for jid, adr in self._orca_qpos_adr.items()})
        return self._hand_command(self._last_hand or self.home_position())

    def _write_hand_ctrl(self, positions_deg: dict[str, float], force_wrist: bool) -> None:
        assert self._data is not None
        for jid, aid in self._orca_act_id.items():
            if jid == "wrist" and force_wrist:
                self._data.ctrl[aid] = math.radians(self._wrist_deg())
                continue
            deg = positions_deg.get(jid)
            if deg is None:
                continue  # not read this time: keep the last control
            self._data.ctrl[aid] = math.radians(float(deg))

    def dispatch_action(self, action: OrcaJointPositions) -> None:
        assert self._model is not None and self._data is not None
        with self._lock:
            prev_cmd = self._nero_cmd.copy()
            guard = self._command_hand_guard and self._arm_ik is not None
            homing = guard and self._arm_ik.homing  # a home move keeps the hand command in force
            if guard:
                # the arm step is checked with the hand command in force (the ghost) as well
                in_force = self._command_hand_in_force()
                self._arm_ik.set_table_hand(self._hand_qpos(in_force))
            if self._arm_ik is not None:
                self._nero_cmd = self._arm_ik.solve(self._data, self._wrist_positions.snapshot())
            command = self._hand_command(action)
            send_hand = self.hand_send_enabled
            if guard:
                held = False
                if homing:
                    # the home path was checked with this hand: no new glove target until it ends,
                    # nothing sent (a pose read from the mirror never becomes a command)
                    command, send_hand = in_force, False
                elif send_hand:
                    # then the new hand command, on the arm command just taken
                    held = not self._arm_ik.table_hand_allows(
                        self._data, prev_cmd, self._nero_cmd, self._hand_qpos(in_force), self._hand_qpos(command))
                    if held:
                        if not self.hand_table_held:
                            logger.warning("hand command would go below the table clearance: hand command held")
                        self.hand_table_holds += 1
                        command = in_force
                    elif self.hand_table_held:
                        logger.info("hand command keeps the table clearance again: hand follows")
                    self._hand_target_sent = self._hand_target_sent or not held
                    # a pose read from the mirror (no hand command taken yet) is never sent as a command
                    send_hand = self._hand_target_sent
                else:
                    command = in_force  # no hand command is sent now: nothing new is taken
                self.hand_table_held = held
                self._hand_target = command
                self._last_hand = command
            else:
                self._last_hand = action
            self._nero.send(self._nero_cmd)
            if send_hand:
                self._orca.send(command)
        # Hardware reads (Orca serial ~40 ms) stay outside the lock so the recorder's
        # get_observation() is not starved by the back-to-back teleop loop.
        self._nero.refresh()
        self._orca.refresh()
        with self._lock:
            self._advance(prev_cmd)

    def refresh(self) -> None:
        """Re-read hardware feedback and update the MuJoCo mirror (no commands sent)."""
        if self._data is None:
            return
        with self._lock:
            if self.hand_feedback_error is not None:
                return  # strict mode stopped: the mirror is never updated again
            self._nero.refresh()
            self._orca.refresh()
            if self._strict_hand:
                problem = self._hand_feedback_problem()
                if problem:
                    # not applied: the mirror must not show a held pose as the current hand
                    self._orca.block_sends("hand feedback invalid", wait=False)
                    self.hand_feedback_error = problem
                    self._viewer_stop.set()
                    logger.error("Orca readback INVALID: mirror stopped (%s)", problem)
                    return
            self._advance(self._nero_cmd.copy())

    def _hand_feedback_problem(self) -> str | None:
        """Why the last hardware Orca reading is not a complete, valid pose (None if it is)."""
        if not self._orca.hardware:
            return None
        issues = self._orca.readback_issues
        if issues:
            return "\n  " + "\n  ".join(format_orca_issue(info) for info in issues.values())
        deg = self._orca.deg or {}
        bad = [j for j in self._orca_joint_ids if deg.get(j) is None or not math.isfinite(float(deg[j]))]
        return f"missing/NaN joints {bad}" if bad else None

    def _settle(self, seconds: float) -> None:
        with self._lock:
            self._last_step_time = None
            for _ in range(max(1, int(round(seconds * self._control_hz)))):
                nstep = max(1, int(1.0 / (self._control_hz * self._timestep)))
                self._advance(self._nero_cmd.copy(), nstep=nstep)

    def _advance(self, prev_cmd: np.ndarray, nstep: int | None = None) -> None:
        """Step physics toward the command (sim) or pin hardware joints to feedback."""
        import mujoco

        now = time.perf_counter()
        if nstep is None:
            if self._last_step_time is None:
                nstep = max(1, int(round(1.0 / (self._control_hz * self._timestep))))
            else:
                nstep = int(round((now - self._last_step_time) / self._timestep))
                nstep = int(np.clip(nstep, 1, MAX_SUBSTEPS))
        self._last_step_time = now

        nero_q = self._nero.q
        hand = self._orca.deg if self._orca.hardware else (self._last_hand or self.home_position()).data
        if self._orca.hardware and hand:
            # a failed joint read (NaN) must not reach the mirror: that joint keeps its last valid pose
            hand = {j: v for j, v in hand.items() if v is not None and math.isfinite(float(v))}
        self._write_hand_ctrl(hand or {}, force_wrist=not self._orca.hardware)
        kinematic_hand = self._kinematic_hand and self._orca.hardware and bool(hand)
        if kinematic_hand:  # joints without a valid reading stay exactly where they were
            hand_rad = {jid: (math.radians(float(hand[jid])) if jid in hand else float(self._data.qpos[adr]))
                        for jid, adr in self._orca_qpos_adr.items()}
        for k in range(nstep):
            if self._nero.hardware:
                target = nero_q if nero_q is not None else prev_cmd
            else:
                # Ramp the arm command across substeps instead of a 15 Hz staircase.
                alpha = (k + 1) / nstep
                target = prev_cmd + alpha * (self._nero_cmd - prev_cmd)
            step_nero(self._model, self._data, nero_ctrl(target))
            if self._nero.hardware and nero_q is not None:
                for adr, dof, q in zip(self._nero_qpos_adr, self._nero_dof_adr, nero_q):
                    self._data.qpos[adr] = q
                    self._data.qvel[dof] = 0.0
            if kinematic_hand:
                for jid, adr in self._orca_qpos_adr.items():
                    self._data.qpos[adr] = hand_rad[jid]
                    self._data.qvel[self._model.jnt_dofadr[self._orca_jnt_id[jid]]] = 0.0
        if self._nero.hardware or kinematic_hand:
            mujoco.mj_forward(self._model, self._data)

    def run_loop(
        self,
        actions_q: queue.Queue[OrcaJointPositions | object],
        stop_event: threading.Event,
    ) -> None:
        assert self._last_hand is not None
        ticker = RateTicker(dt=1.0 / self._control_hz)
        latest = self._last_hand
        while not stop_event.is_set():
            shutdown = False
            try:
                item = actions_q.get_nowait()
                if item is _SHUTDOWN:
                    shutdown = True
                elif isinstance(item, OrcaJointPositions):
                    latest = item
            except queue.Empty:
                pass
            if shutdown:
                break
            try:
                self.dispatch_action(latest)
            except Exception as exc:
                logger.exception("combined sink step failed")
                self._orca.block_sends(f"sink step failed: {exc!r}")
                break
            ticker.tick()

    def close(self) -> None:
        """Close in stages, each done once: viewer / cameras, then the Nero link, then the Orca. A
        stage that failed is retried by the next close(); the Orca is released only by its own close
        (``hand_close_incomplete`` keeps why it was not, until a later close() releases it). New hand
        goals are refused from the start of the first close."""
        with self._close_lock:
            if not self._opened:
                return
            self._orca.begin_close()  # attribute writes only: no new hand goal from here
            if not self._periph_closed:
                self._close_peripherals()
                self._periph_closed = True
            if not self._nero_closed:
                try:
                    self._nero.close()
                    self._nero_closed = True
                except Exception:
                    logger.exception("Nero close failed (retried by the next close)")
            try:  # separate from the Nero stage: its failure never skips the Orca release
                released = self._orca.close()
                reason = self._orca.close_incomplete
            except Exception as exc:
                logger.exception("Orca close failed")
                released, reason = False, f"Orca close raised {exc!r}"
            self.hand_close_incomplete = None if released else (reason or "Orca not released")

    def _close_peripherals(self) -> None:
        self._viewer_stop.set()
        if self._viewer_thread is not None:
            self._viewer_thread.join(timeout=2.0)
        try:
            self._cameras.close()
            if self._renderer is not None:
                self._renderer.close()
            vis = self._viewer
            if vis is not None:
                try:
                    vis.close()
                    # Wait for mujoco's render thread to exit; otherwise glfw.terminate() at
                    # interpreter exit races it and segfaults on the WSL d3d12 GL driver.
                    deadline = time.perf_counter() + 2.0
                    while vis.is_running() and time.perf_counter() < deadline:
                        time.sleep(0.02)
                except Exception:
                    pass
        except Exception:
            logger.exception("Combined sink close failed")
        finally:
            self._model = None
            self._data = None
            self._renderer = None
            self._record_camera = None
            self._viewer = None
            self._viewer_thread = None


def _fake_landmarks(wrist_position: np.ndarray) -> object:
    return type("L", (), {"wrist_position": wrist_position})()


def check_sink() -> None:
    sink = CombinedNeroOrcaSink(show_viewer=False)
    sink.connect()
    ids = sink.joint_ids
    print("dataset joint_ids", ids)
    if len(ids) != 24:
        raise SystemExit(f"expected 24 dataset dofs, got {len(ids)}")
    if ids[:7] != NERO_JOINT_IDS:
        raise SystemExit(f"Nero names should lead the schema: {ids[:7]}")
    if ids[7] != "wrist":
        raise SystemExit(f"orca_core wrist should follow Nero, got {ids[7]!r}")

    home = sink.home_position()
    sink.dispatch_action(home)
    obs = sink.get_observation()
    if obs.joint_state.shape != (24,):
        raise SystemExit(f"state shape {obs.joint_state.shape}, expected (24,)")
    act = sink.dataset_action(home)
    if act.shape != (24,):
        raise SystemExit(f"action shape {act.shape}, expected (24,)")
    if abs(float(act[3]) - math.degrees(1.22)) > 0.05:
        raise SystemExit(f"Nero joint4 command should be rest 1.22 rad, got {act[3]}")
    if abs(float(act[7])) > 1e-6:
        raise SystemExit(f"wrist command should be 0, got {act[7]}")

    flexed = dict(home.as_dict())
    flexed["index_mcp"] = math.degrees(0.8)
    sink.dispatch_action(OrcaJointPositions(flexed))
    for _ in range(8):
        sink.dispatch_action(OrcaJointPositions(flexed))
    after = sink.get_observation().joint_state
    idx = ids.index("index_mcp")
    print("hold nero deg", [round(float(v), 2) for v in after[:7]])
    print(f"index_mcp deg={after[idx]:.2f}  target={flexed['index_mcp']:.2f}")
    if abs(float(after[idx]) - flexed["index_mcp"]) > 12.0:
        raise SystemExit("index_mcp did not track the named command")
    rest_err = max(abs(float(after[i]) - math.degrees(REST_QPOS[i])) for i in range(7))
    if rest_err > 12.0:
        raise SystemExit(f"arm drifted off rest pose without a wrist position ({rest_err:.2f} deg)")

    origin = WristPosition(wrist_image=np.array([0.50, 0.50, 0.12], dtype=np.float64))
    moved = WristPosition(wrist_image=np.array([0.78, 0.28, 0.20], dtype=np.float64))
    sink._wrist_positions.update_from_landmarks(_fake_landmarks(origin.wrist_image))
    sink.dispatch_action(OrcaJointPositions(flexed))
    for _ in range(25):
        sink._wrist_positions.update_from_landmarks(_fake_landmarks(moved.wrist_image))
        time.sleep(0.04)
        sink.dispatch_action(OrcaJointPositions(flexed))
    after_ik = sink.get_observation().joint_state
    act_ik = sink.dataset_action(OrcaJointPositions(flexed))
    arm_state = max(abs(float(after_ik[i]) - math.degrees(REST_QPOS[i])) for i in range(7))
    arm_cmd = max(abs(float(act_ik[i]) - math.degrees(REST_QPOS[i])) for i in range(7))
    print("ik nero deg", [round(float(v), 2) for v in after_ik[:7]])
    print(f"index_mcp after ik deg={after_ik[idx]:.2f}")
    print(f"arm left rest: state={arm_state:.2f} deg  cmd={arm_cmd:.2f} deg")
    if arm_cmd < 8.0:
        raise SystemExit("wrist-image IK did not change the Nero command")
    if arm_state < 5.0:
        raise SystemExit("wrist-image IK did not move the arm off rest")
    if abs(float(after_ik[idx]) - flexed["index_mcp"]) > 12.0:
        raise SystemExit("index_mcp stopped tracking after IK")

    # RGB-D wrist position: palm 10 cm right and 10 cm farther → EE should move ~+Y and ~+X.
    sink.go_home()
    ee_id = sink._arm_ik._ee
    ee_rest = np.array(sink._data.xpos[ee_id], dtype=np.float64)
    rgbd_origin = np.array([0.50, 0.50, 0.12, 0.00, 0.00, 0.60], dtype=np.float64)
    rgbd_moved = np.array([0.65, 0.50, 0.10, 0.10, 0.00, 0.70], dtype=np.float64)
    sink._wrist_positions.update_from_landmarks(_fake_landmarks(rgbd_origin))
    sink.dispatch_action(OrcaJointPositions(flexed))
    for _ in range(40):
        sink._wrist_positions.update_from_landmarks(_fake_landmarks(rgbd_moved))
        time.sleep(0.04)
        sink.dispatch_action(OrcaJointPositions(flexed))
    ee_move = np.array(sink._data.xpos[ee_id], dtype=np.float64) - ee_rest
    print("rgbd ee move (m)", np.round(ee_move, 3))
    if ee_move[0] < 0.05 or ee_move[1] < 0.05:
        raise SystemExit("RGB-D metric wrist position did not move the EE toward +X/+Y")
    img = obs.images["frontal"]
    if img.ndim != 3 or img.shape[2] != 3:
        raise SystemExit(f"bad render shape {img.shape}")
    sink.close()
    print("ok: combined sink tracks fingers and moves Nero from wrist-position IK")


def check_hardware_modes() -> None:
    """Shadow/real output paths against in-memory fake devices (no hardware needed)."""
    cfg = OrcaHandConfig.from_config_path(config_path=str(_orca_core_config_path("right")))
    rng = np.random.default_rng(0)
    q_real = np.array(REST_QPOS) + rng.uniform(-0.2, 0.2, 7)
    q_real[3] = 1.0  # stay inside joint4 limits

    # Shadow: mirror real feedback, never send.
    nero = FakeNero(q_real)
    orca_deg = {jid: float(v) for jid, v in cfg.neutral_position.items()}
    orca_deg["index_mcp"] = 30.0
    orca = FakeOrca(cfg, orca_deg)
    sink = CombinedNeroOrcaSink(
        show_viewer=False, nero_output="shadow", orca_output="shadow",
        nero_device=nero, orca_device=orca,
    )
    sink.connect()
    home = sink.home_position()
    flexed = dict(home.as_dict())
    flexed["index_mcp"] = 70.0
    sink._wrist_positions.update_from_landmarks(
        _fake_landmarks(np.array([0.5, 0.5, 0.12, 0.0, 0.0, 0.6]))
    )
    for _ in range(10):
        sink._wrist_positions.update_from_landmarks(
            _fake_landmarks(np.array([0.6, 0.5, 0.12, 0.1, 0.0, 0.7]))
        )
        sink.dispatch_action(OrcaJointPositions(flexed))
        time.sleep(0.02)
    state = sink.joint_state()
    ids = sink.joint_ids
    arm_err = float(np.max(np.abs(state[:7] - np.degrees(q_real))))
    print(f"shadow: arm state vs real feedback max err {arm_err:.3f} deg, sent={len(nero.sent)}")
    if nero.sent or orca.sent or nero.enabled or orca.enabled:
        raise SystemExit("shadow mode enabled or commanded hardware")
    if arm_err > 0.05:
        raise SystemExit("shadow mode arm state does not mirror real feedback")
    if float(np.max(np.abs(sink._nero_cmd - np.array(REST_QPOS)))) < 0.01:
        raise SystemExit("shadow mode did not compute an IK command")
    sink.close()

    # Real: enable, send rate-limited commands, force wrist 0 on the hand.
    nero = FakeNero(np.array(REST_QPOS))
    orca = FakeOrca(cfg, {jid: float(v) for jid, v in cfg.neutral_position.items()})
    sink = CombinedNeroOrcaSink(
        show_viewer=False, nero_output="real", orca_output="real",
        nero_device=nero, orca_device=orca,
    )
    sink.connect()
    if not (nero.enabled and orca.enabled):
        raise SystemExit("real mode did not enable devices")
    sink._wrist_positions.update_from_landmarks(
        _fake_landmarks(np.array([0.5, 0.5, 0.12, 0.0, 0.0, 0.6]))
    )
    n0 = len(nero.sent)
    last = time.perf_counter()
    max_step_ratio = 0.0
    for _ in range(30):
        sink._wrist_positions.update_from_landmarks(
            _fake_landmarks(np.array([0.6, 0.5, 0.12, 0.15, 0.0, 0.75]))
        )
        before = nero.sent[-1].copy() if nero.sent else None
        sink.dispatch_action(OrcaJointPositions(flexed))
        now = time.perf_counter()
        if before is not None and len(nero.sent) > n0:
            step = float(np.max(np.abs(nero.sent[-1] - before)))
            max_step_ratio = max(max_step_ratio, step / (NERO_MAX_JOINT_SPEED * min(now - last, 0.2) + 1e-6))
        last = now
        time.sleep(0.03)
    print(
        f"real: nero commands={len(nero.sent) - n0}, max step / speed cap={max_step_ratio:.2f}, "
        f"hand commands={len(orca.sent)}"
    )
    if len(nero.sent) - n0 < 10:
        raise SystemExit("real mode did not stream Nero commands")
    if max_step_ratio > 1.3:
        raise SystemExit("real mode Nero command exceeded the joint speed cap")
    if not orca.sent or orca.sent[-1].get("wrist") != 0.0:
        raise SystemExit("real mode hand command missing or wrist not forced to 0")
    if abs(orca.sent[-1].get("index_mcp", 0.0) - 70.0) > 1e-6:
        raise SystemExit("real mode hand command did not carry the finger target")
    idx = ids.index("index_mcp")
    if abs(float(sink.joint_state()[idx]) - 70.0) > 12.0:
        raise SystemExit("real mode hand state does not mirror hand feedback")
    sink.close()
    print("ok: shadow mirrors without sending; real sends rate-limited commands")


def main() -> None:
    parser = argparse.ArgumentParser(description="Combined Nero+Orca sink")
    parser.add_argument("--check", action="store_true", help="sim + fake-hardware self-checks")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.check:
        check_sink()
        check_hardware_modes()
        return
    parser.error("pass --check, or use record_dataset.py / mirror_real.py")


if __name__ == "__main__":
    main()
