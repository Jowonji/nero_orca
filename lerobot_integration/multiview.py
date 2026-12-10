"""Two-view LeRobot recorder on the existing robot contract (D1-MULTIVIEW-SERVER-02, P1).

    python -m lerobot_integration.multiview fake   --out <new dir> [--episodes 3 --frames 30 --faults]
    python -m lerobot_integration.multiview fake   --out <new dir> --action delivered   # real-mode outputs on fake devices
    python -m lerobot_integration.multiview replay --out <new dir> --replay <lerobot root> [--episode 0]
    python -m lerobot_integration.multiview verify --root <recorded dir> [--out report.json]

Views: ZED2i -> ``observation.images.global_rgb``, Gemini fixed on the workbench ->
``observation.images.local_rgb`` (contract.CAMERAS, unchanged). The loop is
``NeroOrcaRobot.get_observation`` -> action source -> ``NeroOrcaRobot.send_action`` (robot.py,
unchanged); this module only adds the camera timing wrapper, the per-step diagnosis, the episode
accept/reject decision and the sidecar logs.

Times (all ``time.monotonic()`` of this PC unless named "device"):

    device capture   the camera's own frame stamp, on the camera clock; None when the source has
                     none (UVC / LeRobot OpenCV cameras). Not converted to host time (offset unmeasured).
    host receive     when ``read()`` returned the frame on this PC (= ObservationMeta.image_stamps)
    observation      ObservationMeta.t_request / t_done (software), NERO device read stamp, ORCA read window
    action           DispatchRecord.t_request / t_done

They are stored per frame in the non-policy column ``timing.monotonic_s`` (TIMING_NAMES, float64,
NaN = not available) and in full in ``meta/d1_multiview/steps/attempt_NNNNNN.jsonl``.

Action label (recording level, ``meta/d1_multiview/recording.json``):

    delivered       ``action`` = DispatchRecord.delivered (what the safety path sent). Needs
                    dispatch=delegate; a step with any joint not sent is a bad step.
    fake_request    dispatch=no_send, ``action`` = the fake action source's request. Not robot data.
    replay_request  dispatch=no_send, ``action`` = a past dataset's action, replayed. Not delivered.

A no-send step is never written as ``delivered``. ``real_training_eligible`` is true only for
device cameras + real-mode outputs + delivered actions; nothing in this module can produce that.

Per step the observation and both frames are diagnosed *before* ``send_action``. On the first bad
observation no action is sent and the episode ends (aborted, rejected). Bad observation = robot
marks it invalid (missing / stale / readback, robot.py); a frame missing; a required host stamp
non-finite or outside the observation window [obs_request, obs_done]; ORCA read window or NERO
stamp non-finite or acausal; camera-state (ORCA read mid) or camera-camera host skew > tolerance;
loop period off; per source sequence contract broken (``contiguous``: gap / reuse / backwards,
``increasing``: reuse / backwards, ``none``: reuse by content hash); a host or device stamp not
increasing for the same camera. A device capture stamp is optional: None = not provided (allowed,
logged ``device_capture_provided: false``), a provided non-finite value is a fault. Device clocks
are never compared with host time or with each other. After sending, the action stamps must be
finite and after the observation, and the action recorded per its label.

An episode is saved only if it ran its full length with every step clean. A rejected episode's
frames are dropped (``clear_episode_buffer``); its diagnosis stays in ``attempts.jsonl`` and the step
log. If ``save_episode`` itself fails, the reason is kept in ``attempts.jsonl`` and
``recording.json["save_failed"]``, the recorder refuses further episodes and ``finalize``, ``verify``
fails, and nothing on disk is deleted (LeRobot may have written part of the episode).

``recording.json["status"]`` is "recording" until ``finalize`` succeeds, then "complete"; a save or
finalize failure sets "save_failed" / "finalize_failed", and a killed process leaves "recording".
The three are final: once reached, ``record_episode`` and ``finalize`` are refused (no reopening, a
second ``finalize`` cannot turn a failure into "complete").
Only "complete" is usable: ``contract.require_usable`` refuses anything else before a loader is
called (replay, verify, smoke_act / smoke_vla / offline_infer, train.sh, deploy_check / make_bundle).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .contract import (
    ACTION,
    CAMERA_BY_KEY,
    CAMERAS,
    D1_COMPLETE,
    D1_SIDECAR,
    D1_TERMINAL,
    GLOBAL_RGB,
    JOINT_NAMES,
    LOCAL_RGB,
    N_JOINTS,
    OBS_STATE,
    TIMING_KEY,
    TIMING_NAMES,
    CameraSpec,
    dataset_features,
    dict_from_vector,
    require_usable,
)
from .robot import BackendReading, LeRobotCameraSource, NeroOrcaRobot

WORK = Path(__file__).resolve().parent.parent / "datasets" / "d1_multiview_server_02"
SIDECAR = Path(D1_SIDECAR)
ACTION_LABELS = ("delivered", "fake_request", "replay_request")
SEQ_CONTRACTS = ("contiguous", "increasing", "none")
DEVICE_CAMERAS = {GLOBAL_RGB: "ZED2i (left eye of the side-by-side frame)", LOCAL_RGB: "Orbbec Gemini, fixed on the workbench"}


class EpisodeAbort(RuntimeError):
    """Raised by an action source (or operator hook) to abort the running episode."""


class RecordingFailed(RuntimeError):
    """The dataset on disk may be incomplete (save_episode failed); it must not be used."""


# ----------------------------------------------------------------------------- camera timing


@dataclass
class CameraFrame:
    image: np.ndarray
    host_receive: float  # monotonic s on this PC
    device_capture: float | None = None  # camera clock, s; None if the source has no stamp
    seq: int | None = None  # source frame counter; None -> content hash is used for reuse checks


class TimedSource:
    """``RgbSource`` for ``NeroOrcaRobot`` that keeps the full ``CameraFrame`` of the last read.

    The wrapped source either has ``read_frame() -> CameraFrame`` (fake / replay / an SDK source
    with a device stamp) or the plain ``read() -> (image, host stamp)`` (``LeRobotCameraSource``).
    ``last`` is None after a failed read.
    """

    def __init__(self, source: Any, provenance: str) -> None:
        self.source = source
        self.provenance = provenance  # fake | replay | device
        # "contiguous": seq must grow by exactly 1 per read (gap = missed frames, <= = reuse/backwards);
        # "increasing": seq must grow (gaps allowed); "none": no seq, reuse found by content hash.
        self.seq_contract = getattr(source, "seq_contract", "none")
        if self.seq_contract not in SEQ_CONTRACTS:
            raise ValueError(f"seq_contract must be one of {SEQ_CONTRACTS}")
        self.last: CameraFrame | None = None
        self.node = None  # camera_input.VideoNode the device view was verified on (device only)

    def begin(self, t: float) -> None:
        """Episode start: a source with a capture stamp drops frames captured before ``t``."""
        if hasattr(self.source, "begin"):
            self.source.begin(t)

    def read(self) -> tuple[np.ndarray, float]:
        self.last = None
        if hasattr(self.source, "read_frame"):
            frame = self.source.read_frame()
        else:
            img, stamp = self.source.read()
            frame = CameraFrame(np.asarray(img), float(stamp))
        self.last = frame
        return frame.image, frame.host_receive


def device_camera_sources(zed_camera: Any, gemini_camera: Any, *, nodes: list | None = None,
                          rules: dict | None = None, max_image_age_s: float = 0.2) -> dict[str, TimedSource]:
    """Contract sources from cameras the operator already connected (opens no camera).

    Each camera must be open on the one node whose USB interface (sensor type) and Pixel Format
    match its rule (``camera_input.DEFAULT_RULES``); an index, a by-id link that now points at IR,
    zero or several candidates are refused (``NodeSelectionError``). ``nodes`` defaults to the
    live sysfs listing. ZED2i over UVC gives a side-by-side frame -> left half. Frames carry the
    LeRobot capture stamp for the episode start gate (``camera_input.FreshCameraSource``); no
    device stamp, so device_capture stays None until the SDK time base is measured (D18).
    """
    from .camera_input import DEFAULT_RULES, FreshCameraSource, check_camera_node, list_nodes, select_node

    rules = rules or DEFAULT_RULES
    nodes = list_nodes() if nodes is None else nodes
    out = {}
    for key, cam, crop in ((GLOBAL_RGB, zed_camera, "left_half"), (LOCAL_RGB, gemini_camera, None)):
        node = select_node(nodes, rules[key])
        check_camera_node(cam, node, rules[key].fourcc)
        out[key] = TimedSource(FreshCameraSource(cam, crop=crop, max_age_s=max_image_age_s), "device")
        out[key].node = node
    return out


def fake_image(spec: CameraSpec, seq: int) -> np.ndarray:
    """Deterministic frame for ``seq``: gradient + a moving square (so views are not constant)."""
    h, w, _ = spec.shape
    img = np.zeros(spec.shape, dtype=np.uint8)
    img[..., 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    img[..., 2] = 60 if spec.key == GLOBAL_RGB else 140
    phase = 0.15 * seq
    cy, cx = int(h / 2 + 0.3 * h * math.sin(phase)), int(w / 2 + 0.3 * w * math.cos(phase))
    img[max(cy - 24, 0) : cy + 24, max(cx - 24, 0) : cx + 24, 1] = 255
    return img


class FakeCameraSource:
    """Synthetic camera with a device clock and injectable faults, keyed by read number (0-based).

    faults: {read_no: kind}
      drop        read raises (frame missing)
      reuse       returns the previous frame again (same seq and device stamp)
      stale       host receive 0.5 s in the past (robot rejects it: older than max_image_age_s)
      skew        host receive 0.1 s in the past (passes the robot age gate, outside the observation window)
      nan_host    host receive NaN (passes the robot age gate: NaN > limit is False)
      future      host receive 0.05 s after now (after the observation finished)
      seq_gap     seq jumps by 2 (one frame missed by the source)
      device_nan  device capture NaN (a provided stamp that is abnormal, not "not provided")
    """

    seq_contract = "contiguous"

    def __init__(self, spec: CameraSpec, faults: dict[int, str] | None = None,
                 device_offset_s: float = 1000.0, latency_s: float = 0.008) -> None:
        self.spec = spec
        self.faults = dict(faults or {})
        self.device_offset_s = device_offset_s
        self.latency_s = latency_s
        self.reads = 0
        self.seq = -1
        self._prev: CameraFrame | None = None

    def read_frame(self) -> CameraFrame:
        n, self.reads = self.reads, self.reads + 1
        fault = self.faults.get(n)
        if fault == "drop":
            raise RuntimeError(f"fake {self.spec.key}: frame dropped (read {n})")
        now = time.monotonic()
        if fault == "reuse" and self._prev is not None:
            return CameraFrame(self._prev.image, now, self._prev.device_capture, self._prev.seq)
        self.seq += 2 if fault == "seq_gap" else 1
        host = now - {"stale": 0.5, "skew": 0.1, "future": -0.05}.get(fault or "", 0.0)
        host = float("nan") if fault == "nan_host" else host
        dev = float("nan") if fault == "device_nan" else now - self.latency_s + self.device_offset_s
        frame = CameraFrame(fake_image(self.spec, self.seq), host, dev, self.seq)
        self._prev = frame
        return frame


class ReplayCameraSource:
    """Frames of one episode of an existing LeRobot dataset, in order (provenance "replay").

    Host receive is the replay time; the past capture time is unknown, so device_capture is None.
    ``seq`` is the source dataset index. Reading past the episode end raises (frame missing).
    """

    seq_contract = "contiguous"

    def __init__(self, ds: Any, dataset_key: str, spec: CameraSpec, episode: int = 0) -> None:
        shape = tuple(ds.meta.features[dataset_key]["shape"])
        if shape != spec.shape:
            raise ValueError(f"{dataset_key} {shape} cannot replay as {spec.key} {spec.shape}")
        e = ds.meta.episodes[episode]
        self.ds, self.key = ds, dataset_key
        self.idx, self.end = int(e["dataset_from_index"]), int(e["dataset_to_index"])

    def read_frame(self) -> CameraFrame:
        from .smoke_act import _to_hwc_uint8

        if self.idx >= self.end:
            raise RuntimeError(f"replay {self.key}: episode ended")
        i, self.idx = self.idx, self.idx + 1
        img = self.ds[i][self.key]
        img = img if isinstance(img, np.ndarray) else _to_hwc_uint8(img)
        return CameraFrame(img, time.monotonic(), None, i)


class _ItemCache:
    """Decodes the replayed frames before the timed loop (decoding inside it breaks the period)."""

    def __init__(self, ds: Any) -> None:
        self.ds, self.meta, self.fps, self._items = ds, ds.meta, ds.fps, {}

    def preload(self, lo: int, hi: int) -> None:
        from .smoke_act import _to_hwc_uint8

        for i in range(lo, hi):
            item = dict(self.ds[i])
            for k in self.meta.camera_keys:
                item[k] = _to_hwc_uint8(item[k])  # HWC uint8 now, not in the loop
            self._items[i] = item

    def __getitem__(self, i: int):
        if i not in self._items:
            self._items[i] = self.ds[i]
        return self._items[i]


class ReplayBackend:
    """``SafetyBackend`` that replays ``observation.state`` of one past episode; never delivers.

    Use with dispatch="no_send" only (``deliver`` raises).
    """

    def __init__(self, ds: Any, episode: int = 0) -> None:
        e = ds.meta.episodes[episode]
        self.ds, self.idx, self.end = ds, int(e["dataset_from_index"]), int(e["dataset_to_index"])
        self.modes = ("replay", "replay")

    def read(self) -> BackendReading:
        if self.idx >= self.end:
            return BackendReading(None, None, False, None)
        s = self.ds[self.idx]
        self.idx += 1
        q = s[OBS_STATE].numpy().astype(np.float64)
        now = time.monotonic()
        return BackendReading(q[:7], now, True, dict(zip(JOINT_NAMES[7:], q[7:].tolist())), {}, now, now)

    def deliver(self, requested_deg):
        raise RuntimeError("ReplayBackend never delivers (use dispatch=no_send)")


# ----------------------------------------------------------------------------- action sources


class FakeActionSource:
    """Request = observed state + a small sine (deg). Stays inside the NeroOutput tracking hold."""

    label = "fake_request"

    def __init__(self, amplitude_deg: float = 0.5) -> None:
        self.amplitude = amplitude_deg

    def __call__(self, obs: dict, step: int) -> dict[str, float]:
        q = np.array([obs[n] for n in JOINT_NAMES], dtype=np.float64)
        return dict_from_vector(q + self.amplitude * math.sin(0.3 * step))


class ReplayActionSource:
    """Request = the ``action`` of one past episode, in order (label replay_request)."""

    label = "replay_request"

    def __init__(self, ds: Any, episode: int = 0) -> None:
        e = ds.meta.episodes[episode]
        self.ds, self.lo, self.end = ds, int(e["dataset_from_index"]), int(e["dataset_to_index"])

    def __call__(self, obs: dict, step: int) -> dict[str, float]:
        if self.lo + step >= self.end:
            raise EpisodeAbort("replay action source: episode ended")
        return dict_from_vector(self.ds[self.lo + step][ACTION].numpy())


# ----------------------------------------------------------------------------- recorder


@dataclass
class RecorderConfig:
    fps: int = 15
    action_label: str = "fake_request"
    max_period_error_s: float | None = None  # default 0.5 / fps
    max_camera_state_skew_s: float | None = None  # |host receive - state reference|, default 1 / fps
    max_camera_camera_skew_s: float | None = None  # default 1 / fps
    image_writer_threads: int = 4
    preflight_frames: int = 5  # frames read per device view before the dataset is created

    def __post_init__(self) -> None:
        if self.action_label not in ACTION_LABELS:
            raise ValueError(f"action_label must be one of {ACTION_LABELS}")
        p = 1.0 / self.fps
        self.max_period_error_s = 0.5 * p if self.max_period_error_s is None else self.max_period_error_s
        self.max_camera_state_skew_s = p if self.max_camera_state_skew_s is None else self.max_camera_state_skew_s
        self.max_camera_camera_skew_s = p if self.max_camera_camera_skew_s is None else self.max_camera_camera_skew_s


@dataclass
class EpisodeResult:
    attempt: int
    episode_index: int | None  # None = rejected (not in the dataset)
    accepted: bool
    frames: int
    planned_frames: int
    aborted: str | None
    reasons: list[str] = field(default_factory=list)  # distinct problems with their step counts


def _nan(x) -> float:
    return float("nan") if x is None else float(x)


def _finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _json_num(x):
    """A non-finite camera stamp or state value is logged as its string ("nan", "inf") so it stands out."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else str(x)


def _digest(img: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(img).tobytes(), digest_size=8).hexdigest()


class MultiViewRecorder:
    """Records episodes from an injected ``NeroOrcaRobot`` into a new LeRobot dataset."""

    def __init__(self, root: Path, robot: NeroOrcaRobot, sources: dict[str, TimedSource],
                 cfg: RecorderConfig, *, repo_id: str | None = None, notes: dict | None = None) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if sorted(sources) != sorted(c.key for c in CAMERAS):
            raise ValueError(f"sources must be exactly {[c.key for c in CAMERAS]}")
        if robot.cameras.keys() != sources.keys() or any(robot.cameras[k] is not sources[k] for k in sources):
            raise ValueError("robot.cameras must be the TimedSource objects given here")
        if not robot.config.allow_invalid_observation:
            raise ValueError("robot needs allow_invalid_observation=True (invalid steps are diagnosed, not raised)")
        if cfg.action_label == "delivered" and robot.config.dispatch != "delegate":
            raise ValueError("action_label 'delivered' needs dispatch='delegate'; a no-send action is never delivered")
        if cfg.action_label != "delivered" and robot.config.dispatch != "no_send":
            raise ValueError(f"action_label {cfg.action_label!r} is a request label; use dispatch='no_send'")
        root = Path(root)
        if root.exists():
            raise FileExistsError(f"{root} exists; choose a new output path")
        preflight_report = None
        device = {k: s for k, s in sources.items() if s.provenance == "device"}
        if device:  # before the dataset exists: a wrong node / IR / flat view leaves nothing on disk
            from .camera_input import preflight

            if any(s.node is None for s in device.values()):
                raise ValueError("device views need a verified node (use device_camera_sources)")
            preflight_report = preflight(device, frames=cfg.preflight_frames,
                                         shapes={k: CAMERA_BY_KEY[k].shape for k in device})
        self.root, self.robot, self.sources, self.cfg = root, robot, sources, cfg
        feats = dataset_features()
        feats[TIMING_KEY] = {"dtype": "float64", "shape": (len(TIMING_NAMES),), "names": list(TIMING_NAMES)}
        self.ds = LeRobotDataset.create(repo_id=repo_id or f"local/{root.name}", fps=cfg.fps, features=feats,
                                        root=root, robot_type=robot.robot_type, use_videos=True)
        self.ds.start_image_writer(num_processes=0, num_threads=cfg.image_writer_threads)
        self.side = root / SIDECAR
        (self.side / "steps").mkdir(parents=True)
        self.attempts: list[EpisodeResult] = []
        modes = getattr(robot.backend, "modes", ("unknown", "unknown"))
        provs = {k: s.provenance for k, s in sources.items()}
        self.recording = {
            "task_id": "D1-MULTIVIEW-SERVER-02",
            "status": "recording",  # -> "complete" only at the end of a successful finalize()
            "created": time.strftime("%F %T"),
            "fps": cfg.fps,
            "action_label": cfg.action_label,
            "dispatch": robot.config.dispatch,
            "backend_modes": {"nero": modes[0], "orca": modes[1]},
            "allow_real_dispatch": bool(getattr(robot.backend, "allow_real_dispatch", False)),
            "cameras": {c.key: {"dataset_key": c.dataset_key, "device": DEVICE_CAMERAS[c.key],
                                "shape": list(c.shape), "provenance": provs[c.key],
                                "node": asdict(sources[c.key].node) if sources[c.key].node else None} for c in CAMERAS},
            "camera_preflight": preflight_report,
            "real_training_eligible": (cfg.action_label == "delivered" and all(p == "device" for p in provs.values())
                                       and tuple(modes) == ("real", "real")),
            "joint_names": list(JOINT_NAMES), "units": "deg",
            "timing": {"key": TIMING_KEY, "names": list(TIMING_NAMES), "timebase": "time.monotonic() of the recording PC; "
                       "*_device_capture on the camera clock (not converted), NaN when unavailable"},
            "thresholds": asdict(cfg),
            "notes": notes or {},
        }
        self._write_recording()

    def _require_open(self, what: str) -> None:
        """complete / save_failed / finalize_failed are final: nothing more is recorded or finalized."""
        status = self.recording["status"]
        if status in D1_TERMINAL:
            if status != D1_COMPLETE:
                try:  # release the writer threads; the dataset stays as it is
                    self.ds.stop_image_writer()
                except Exception:
                    pass
            raise RecordingFailed(f"{self.root} is {status!r} (final); {what} refused, start a new recording")

    def _write_recording(self) -> None:
        self.recording["attempts"] = len(self.attempts)
        self.recording["accepted_episodes"] = sum(a.accepted for a in self.attempts)
        tmp = self.side / "recording.json.tmp"  # atomic: a crash never leaves half a file
        tmp.write_text(json.dumps(self.recording, indent=2, ensure_ascii=False))
        os.replace(tmp, self.side / "recording.json")

    # -- one step -------------------------------------------------------------------
    # Clock rule: only stamps on the same clock are compared. Host stamps (time.monotonic of this
    # PC: observation request/done, ORCA read window, camera host receive, NERO "first seen" stamp
    # from hardware.py) are compared with each other; a device capture stamp is compared only with
    # earlier stamps of the same camera. The observation window [obs_request, obs_done], measured
    # by the robot around every read, is the reference all host stamps must fall into.
    def _diagnose_obs(self, step: int, meta, frames: dict[str, CameraFrame | None], prev: dict | None,
                      start: dict | None = None) -> dict:
        cfg = self.cfg
        problems = list(meta.problems)
        t0, t1 = meta.t_request, meta.t_done
        win_ok = _finite(t0) and _finite(t1) and t0 <= t1
        if not win_ok:
            problems.append("observation window non-finite or reversed")
        inside = (lambda t: win_ok and _finite(t) and t0 <= t <= t1)
        orca_mid = None
        if meta.orca_read_start is not None or meta.orca_read_end is not None:
            if not (inside(meta.orca_read_start) and inside(meta.orca_read_end) and meta.orca_read_start <= meta.orca_read_end):
                problems.append("orca read window outside observation window or non-finite")
            else:
                orca_mid = 0.5 * (meta.orca_read_start + meta.orca_read_end)
        if meta.nero_stamp is not None and not (_finite(meta.nero_stamp) and win_ok and meta.nero_stamp <= t1):
            problems.append("nero stamp non-finite or after observation done")
        state_ref = orca_mid if orca_mid is not None else (0.5 * (t0 + t1) if win_ok else None)
        cams: dict[str, dict | None] = {}
        for key, f in frames.items():
            if f is None:
                problems.append(f"{key}: frame missing")
                cams[key] = None
                continue
            src = self.sources[key]
            c = {"host_receive": _json_num(f.host_receive), "device_capture": _json_num(f.device_capture),
                 "device_capture_provided": f.device_capture is not None, "seq": f.seq,
                 "digest": _digest(f.image), "mean_rgb": [round(float(x), 3) for x in f.image.reshape(-1, 3).mean(0)]}
            cams[key] = c
            if not inside(f.host_receive):
                problems.append(f"{key}: host receive non-finite or outside observation window")
            elif state_ref is not None and abs(f.host_receive - state_ref) > cfg.max_camera_state_skew_s:
                problems.append(f"{key}: camera-state skew {f.host_receive - state_ref:+.3f}s")
            if f.device_capture is not None and not _finite(f.device_capture):
                problems.append(f"{key}: device capture provided but non-finite")
            if src.seq_contract != "none" and f.seq is None:
                problems.append(f"{key}: sequence missing (source contract {src.seq_contract})")
            p = (prev or {}).get("cameras", {}).get(key)
            s0 = (start or {}).get(key) if prev is None else None
            if s0 and ((f.seq is not None and f.seq == s0["seq"]) or c["digest"] == s0["digest"]):
                # only identity is compared across the start: the earlier frame may itself have been faulty
                problems.append(f"{key}: frame reused from before the episode start")
            if src.provenance == "device":
                from .camera_input import is_grey, structure_problems

                bad = structure_problems(f.image)
                problems += [f"{key}: {b}" for b in bad]
                if not bad and is_grey(f.image):
                    problems.append(f"{key}: grey frame (R=G=B), not an RGB view")
            if p:
                if f.seq is not None and p["seq"] is not None:
                    d = f.seq - p["seq"]
                    if d == 0:
                        problems.append(f"{key}: frame reused")
                    elif d < 0:
                        problems.append(f"{key}: sequence backwards")
                    elif d > 1 and src.seq_contract == "contiguous":
                        problems.append(f"{key}: sequence gap {d - 1} frame(s)")
                elif c["digest"] == p["digest"]:
                    problems.append(f"{key}: frame reused")
                if _finite(f.host_receive) and _finite(p["host_receive"]) and f.host_receive <= p["host_receive"]:
                    problems.append(f"{key}: host receive not increasing")
                if _finite(f.device_capture) and _finite(p["device_capture"]) and f.device_capture <= p["device_capture"]:
                    problems.append(f"{key}: device capture not increasing")
        g, lo = cams.get(GLOBAL_RGB), cams.get(LOCAL_RGB)
        if g and lo and _finite(g["host_receive"]) and _finite(lo["host_receive"]) \
                and abs(g["host_receive"] - lo["host_receive"]) > cfg.max_camera_camera_skew_s:
            problems.append(f"camera-camera skew {g['host_receive'] - lo['host_receive']:+.3f}s")
        if prev is not None and win_ok:
            dt = t1 - prev["obs"]["t_done"]
            if abs(dt - 1.0 / cfg.fps) > cfg.max_period_error_s:
                problems.append(f"loop period {dt:.3f}s (target {1.0 / cfg.fps:.3f}s)")
        return {
            "step": step,
            "obs": {"t_request": t0, "t_done": t1, "nero_stamp": meta.nero_stamp,
                    "orca_read_start": meta.orca_read_start, "orca_read_end": meta.orca_read_end,
                    "state_ref": state_ref, "valid": meta.valid, "problems": list(meta.problems)},
            "cameras": cams,
            "dispatch": None,  # filled only if the observation was clean and an action was sent
            "problems": problems,
            "_orca_mid": orca_mid,
        }

    def _diagnose_action(self, log: dict, rec) -> None:
        problems = log["problems"]
        t1 = log["obs"]["t_done"]
        if not (_finite(rec.t_request) and _finite(rec.t_done) and t1 <= rec.t_request <= rec.t_done):
            problems.append("action stamps non-finite or not after the observation")
        if self.cfg.action_label == "delivered":
            if not np.isfinite(rec.delivered).all() or (rec.nero_status, rec.orca_status) != ("sent", "sent"):
                problems.append(f"action not delivered (nero {rec.nero_status}, orca {rec.orca_status})")
        elif rec.nero_status == "rejected" or not np.isfinite(rec.requested).all():
            problems.append(f"action request rejected ({'; '.join(rec.reasons)})")
        log["dispatch"] = {"t_request": rec.t_request, "t_done": rec.t_done, "mode": rec.mode,
                           "requested": rec.requested.tolist(), "delivered": rec.delivered.tolist(),
                           "nero_status": rec.nero_status, "orca_status": rec.orca_status, "reasons": list(rec.reasons)}
        cams, o = log["cameras"], log["obs"]
        g, lo = cams.get(GLOBAL_RGB) or {}, cams.get(LOCAL_RGB) or {}
        log["timing"] = [o["t_request"], o["t_done"], _nan(o["nero_stamp"]), _nan(log.pop("_orca_mid")),
                         _nan(g.get("host_receive")), _nan(lo.get("host_receive")),
                         _nan(g.get("device_capture")), _nan(lo.get("device_capture")), rec.t_request, rec.t_done]

    # -- one episode ----------------------------------------------------------------
    def record_episode(self, frames: int, task: str, action_source: Callable[[dict, int], dict]) -> EpisodeResult:
        self._require_open("record_episode")
        attempt = len(self.attempts)
        period = 1.0 / self.cfg.fps
        logs: list[dict] = []
        aborted: str | None = None
        interrupt: BaseException | None = None
        prev = None
        # Start gate: the last frame each view gave before this episode (previous episode or
        # preflight) is the reference for step 0, so a frame left over from before the start is
        # "reused", not new; a source with a capture stamp drops frames captured before t_begin.
        start = {k: {"seq": s.last.seq, "digest": _digest(s.last.image)}
                 for k, s in self.sources.items() if s.last is not None}
        t_begin = time.monotonic()
        for s in self.sources.values():
            s.begin(t_begin)
        t_next = t_begin
        try:
            for step in range(frames):
                delay = t_next - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                t_next += period
                obs = self.robot.get_observation()
                meta = self.robot.last_observation_meta
                cam_frames = {k: s.last for k, s in self.sources.items()}
                log = self._diagnose_obs(step, meta, cam_frames, prev, start)  # before any action is sent
                state = np.array([obs[n] for n in JOINT_NAMES], dtype=np.float32)
                log["obs"]["state"] = [_json_num(x) for x in state]
                logs.append(log)
                if log["problems"]:
                    log.pop("_orca_mid")
                    # no action on a bad observation; the episode ends here (it cannot be training data)
                    raise EpisodeAbort(f"bad observation at step {step}, no action sent")
                self.robot.send_action(action_source(obs, step))
                self._diagnose_action(log, self.robot.last_dispatch)
                rec = self.robot.last_dispatch
                prev = log
                act = rec.delivered if self.cfg.action_label == "delivered" else rec.requested
                frame = {
                    OBS_STATE: state,
                    ACTION: np.asarray(act, dtype=np.float32),
                    TIMING_KEY: np.array(log["timing"], dtype=np.float64),
                    "task": task,
                }
                for c in CAMERAS:
                    frame[c.dataset_key] = obs[c.key]
                self.ds.add_frame(frame)
        except KeyboardInterrupt as exc:
            aborted, interrupt = "operator interrupt", exc
        except Exception as exc:  # EpisodeAbort or any failure: the episode is not training data
            aborted = f"{type(exc).__name__}: {exc}"
            logs.append({"step": len(logs), "abort": aborted, "traceback": traceback.format_exc()})
        for log in logs:
            log.pop("_orca_mid", None)

        counts: dict[str, int] = {}
        for log in logs:
            for p in log.get("problems", []):
                kind = " ".join(re.sub(r"\(.*\)|[+-]?\d[\d.]*s?", "", p).split())  # drop values
                counts[kind] = counts.get(kind, 0) + 1
        n_ok = sum(1 for log in logs if "problems" in log and not log["problems"] and log.get("dispatch"))
        accepted = aborted is None and n_ok == frames and not counts
        reasons = [f"{k} x{v}" for k, v in counts.items()]
        if aborted:
            reasons.insert(0, f"aborted: {aborted}")
        if n_ok != frames and not aborted:
            reasons.append(f"short: {n_ok}/{frames} frames")
        save_error = None
        if accepted:
            ep = self.ds.num_episodes
            try:
                self.ds.save_episode()
            except Exception as exc:
                # LeRobot may have written part of this episode (parquet / video / meta). The dataset
                # is marked unusable and the recorder refuses further episodes; nothing is deleted.
                save_error = f"{type(exc).__name__}: {exc}"
                accepted, ep = False, None
                reasons.append(f"save_episode failed: {save_error}")
                self.recording["status"] = "save_failed"
                self.recording["save_failed"] = {"attempt": attempt, "error": save_error,
                                                 "traceback": traceback.format_exc()}
        else:
            ep = None
            self.ds.clear_episode_buffer()
        result = EpisodeResult(attempt, ep, accepted, n_ok, frames, aborted, reasons)
        with open(self.side / "steps" / f"attempt_{attempt:06d}.jsonl", "w") as fh:
            for log in logs:
                fh.write(json.dumps(log) + "\n")
        with open(self.side / "attempts.jsonl", "a") as fh:
            fh.write(json.dumps({**asdict(result), "task": task, "save_error": save_error}) + "\n")
        self.attempts.append(result)
        self._write_recording()
        if save_error is not None:
            raise RecordingFailed(f"attempt {attempt}: save_episode failed ({save_error}); "
                                  f"{self.root} is marked save_failed and must not be used")
        if interrupt is not None:
            raise interrupt
        return result

    def finalize(self) -> None:
        self._require_open("finalize")
        try:
            self.ds.stop_image_writer()
            self.ds.finalize()
        except Exception as exc:
            self.recording["status"] = "finalize_failed"
            self.recording["finalize_failed"] = {"error": f"{type(exc).__name__}: {exc}",
                                                 "traceback": traceback.format_exc()}
            self._write_recording()
            raise RecordingFailed(f"{self.root}: finalize failed ({exc}); marked finalize_failed, not usable") from exc
        self.recording["status"] = D1_COMPLETE
        self.recording["finalized"] = time.strftime("%F %T")
        self._write_recording()


# ----------------------------------------------------------------------------- verification


def verify(root: Path, repo_id: str | None = None, image_tol: float = 4.0) -> dict:
    """Load the recorded dataset with LeRobot and replay it against the sidecar step logs.

    Checks: only accepted attempts are episodes; per frame state / action / timing equal the logged
    values (float32 / float64 exact); frame_index contiguous, timestamp = frame_index / fps, episode
    boundaries; decoded images at first / middle / last frame of each episode match the logged
    per-channel mean within ``image_tol`` (video is lossy); 24-D names; both views present.
    """
    import pandas as pd
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .smoke_act import _to_hwc_uint8

    root = Path(root)
    side = root / SIDECAR
    try:  # incomplete (not finalized, save / finalize failed): not loaded, not usable
        require_usable(root)
    except ValueError as exc:
        return {"status": "fail", "root": str(root), "checks": {"usable": False}, "error": str(exc)}
    rec = json.loads((side / "recording.json").read_text())
    attempts = [json.loads(x) for x in (side / "attempts.jsonl").read_text().splitlines() if x.strip()]
    accepted = [a for a in attempts if a["accepted"]]
    ds = LeRobotDataset(repo_id or f"local/{root.name}", root=root)
    df = pd.concat([pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet"))], ignore_index=True)
    df = df.sort_values("index").reset_index(drop=True)
    checks: dict[str, Any] = {
        "no_save_failure": not rec.get("save_failed"),
        "episodes_equal_accepted_attempts": ds.num_episodes == len(accepted),
        "frames_equal_accepted_frames": ds.num_frames == sum(a["frames"] for a in accepted) == len(df),
        "state_names": ds.meta.features[OBS_STATE]["names"] == list(JOINT_NAMES),
        "action_names": ds.meta.features[ACTION]["names"] == list(JOINT_NAMES),
        "views": sorted(ds.meta.camera_keys) == sorted(c.dataset_key for c in CAMERAS),
        "fps": ds.fps == rec["fps"],
    }
    episodes, mismatches = [], []
    for a in accepted:
        ep = a["episode_index"]
        e = ds.meta.episodes[ep]
        lo, hi = int(e["dataset_from_index"]), int(e["dataset_to_index"])
        logs = [json.loads(x) for x in (side / "steps" / f"attempt_{a['attempt']:06d}.jsonl").read_text().splitlines()]
        rows = df.iloc[lo:hi]
        act_field = "delivered" if rec["action_label"] == "delivered" else "requested"
        ok_state = ok_action = ok_timing = True
        for log, (_, row) in zip(logs, rows.iterrows()):
            if not np.array_equal(np.asarray(row[OBS_STATE], np.float32), np.asarray(log["obs"]["state"], np.float32)):
                ok_state = False
            if not np.array_equal(np.asarray(row[ACTION], np.float32), np.asarray(log["dispatch"][act_field], np.float32)):
                ok_action = False
            if not np.array_equal(np.asarray(row[TIMING_KEY], np.float64), np.asarray(log["timing"], np.float64), equal_nan=True):
                ok_timing = False
        # LeRobot __getitem__ replay at the boundaries: state equals the stored row, images decode
        idxs = sorted({lo, (lo + hi) // 2, hi - 1})
        img_diff = {}
        for i in idxs:
            s = ds[i]
            if not torch.equal(s[OBS_STATE], torch.tensor(np.asarray(df.iloc[i][OBS_STATE], np.float32))):
                ok_state = False
            log = logs[i - lo]
            for c in CAMERAS:
                got = _to_hwc_uint8(s[c.dataset_key]).reshape(-1, 3).mean(0)
                img_diff[f"{i}:{c.key}"] = float(np.abs(got - np.asarray(log["cameras"][c.key]["mean_rgb"])).max())
        fi = rows["frame_index"].to_numpy()
        boundary_ok = (len(rows) == len(logs) == a["frames"] and (rows["episode_index"] == ep).all()
                       and np.array_equal(fi, np.arange(len(rows)))
                       and np.allclose(rows["timestamp"].to_numpy(), fi / ds.fps, atol=1e-6))
        finite = bool(np.isfinite(np.stack(rows[OBS_STATE].to_numpy())).all()
                      and np.isfinite(np.stack(rows[ACTION].to_numpy())).all())
        mono = bool(np.all(np.diff(np.stack(rows[TIMING_KEY].to_numpy())[:, 1]) > 0))
        row = {"episode": ep, "attempt": a["attempt"], "frames": len(rows), "boundary_ok": bool(boundary_ok),
               "state_replay_equal": ok_state, "action_equal_log": ok_action, "timing_equal_log": ok_timing,
               "finite": finite, "obs_done_increasing": mono, "image_mean_abs_diff_max": img_diff}
        if not (boundary_ok and ok_state and ok_action and ok_timing and finite and mono
                and all(v <= image_tol for v in img_diff.values())):
            mismatches.append(ep)
        episodes.append(row)
    notes = rec.get("notes", {})
    if notes.get("replay_root") and accepted:  # replayed state / action equal the source episode
        src = pd.concat([pd.read_parquet(p) for p in sorted((Path(notes["replay_root"]) / "data").rglob("*.parquet"))])
        src = src[src["episode_index"] == notes["episode"]].sort_values("frame_index").head(len(df))
        checks["replay_state_equal_source"] = bool(np.array_equal(np.stack(df[OBS_STATE].to_numpy()), np.stack(src[OBS_STATE].to_numpy())))
        checks["replay_action_equal_source"] = bool(np.array_equal(np.stack(df[ACTION].to_numpy()), np.stack(src[ACTION].to_numpy())))
    status = "pass" if all(checks.values()) and not mismatches else "fail"
    return {"status": status, "root": str(root), "action_label": rec["action_label"],
            "real_training_eligible": rec["real_training_eligible"], "checks": checks,
            "attempts": [{k: a[k] for k in ("attempt", "episode_index", "accepted", "frames", "reasons")} for a in attempts],
            "episodes": episodes, "mismatched_episodes": mismatches}


# ----------------------------------------------------------------------------- fake / replay rigs


def fake_rig(action: str = "fake_request", faults: dict[str, dict[int, str]] | None = None):
    """NeroOrcaRobot on ``hardware.FakeNero`` / ``FakeOrca`` behind the production NeroOutput / OrcaOutput.

    action="fake_request": shadow outputs, dispatch no_send. action="delivered": real-mode outputs
    on the fake devices with allow_real_dispatch (only fake devices are ever constructed here).
    """
    from orca_core import OrcaHandConfig

    from hardware import FakeNero, FakeOrca, NeroOutput, OrcaOutput

    from .contract import ORCA_JOINTS
    from .robot import ExistingSafetyPathBackend, NeroOrcaRobotConfig

    hand_cfg = OrcaHandConfig.from_config_path(
        config_path=str(Path(__file__).resolve().parent.parent / "config" / "orcahand_right" / "config.yaml"))
    nero_dev = FakeNero(np.array([0.0, 0.0, 0.0, 1.22, 0.0, 0.0, 1.31]))
    orca_dev = FakeOrca(hand_cfg, {j: 1.0 for j in ORCA_JOINTS})
    mode = "real" if action == "delivered" else "shadow"
    nero, orca = NeroOutput(mode, nero_dev, 20), OrcaOutput(mode, orca_dev)
    nero.connect()
    orca.connect()
    faults = faults or {}
    sources = {c.key: TimedSource(FakeCameraSource(c, faults.get(c.key)), "fake") for c in CAMERAS}
    robot = NeroOrcaRobot(
        NeroOrcaRobotConfig(dispatch="delegate" if action == "delivered" else "no_send", allow_invalid_observation=True),
        backend=ExistingSafetyPathBackend(nero, orca, allow_real_dispatch=action == "delivered"),
        cameras=sources)
    robot.connect()
    return robot, sources, (nero_dev, orca_dev)


def replay_rig(replay_root: Path, episode: int = 0, local_key: str | None = None, global_key: str | None = None,
               frames: int | None = None):
    """State and actions from a past dataset episode; each view replayed from a dataset key or fake.

    The first ``frames`` (default: all) of the episode are decoded into memory first: limit them for
    long episodes (about 1.6 MB per frame for the two views)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .robot import NeroOrcaRobotConfig

    require_usable(replay_root)  # before the loader: an incomplete D1 recording is never replayed
    ds = _ItemCache(LeRobotDataset(f"local/{Path(replay_root).name}", root=replay_root))
    keys = {GLOBAL_RGB: global_key, LOCAL_RGB: local_key}
    for k in keys:
        if keys[k] is None and CAMERA_BY_KEY[k].dataset_key in ds.meta.camera_keys:
            keys[k] = CAMERA_BY_KEY[k].dataset_key
    sources = {k: TimedSource(ReplayCameraSource(ds, keys[k], CAMERA_BY_KEY[k], episode), "replay") if keys[k]
               else TimedSource(FakeCameraSource(CAMERA_BY_KEY[k]), "fake") for k in keys}
    robot = NeroOrcaRobot(NeroOrcaRobotConfig(dispatch="no_send", allow_invalid_observation=True),
                          backend=ReplayBackend(ds, episode), cameras=sources)
    robot.connect()
    e = ds.meta.episodes[episode]
    length = min(int(e["length"]), frames or int(e["length"]))
    ds.preload(int(e["dataset_from_index"]), int(e["dataset_from_index"]) + length)
    return robot, sources, ReplayActionSource(ds, episode), length, {"replay_root": str(replay_root), "episode": episode,
                                                                      "view_keys": keys}


def inject_fault(sources: dict[str, TimedSource], key: str, kind: str, at_step: int) -> None:
    """Schedule a FakeCameraSource fault at ``at_step`` of the next episode (one read per step)."""
    src = sources[key].source
    src.faults[src.reads + at_step] = kind


DEMO_PLAN = [("clean", None), ("local drop", (LOCAL_RGB, "drop")), ("global reuse", (GLOBAL_RGB, "reuse")),
             ("global skew", (GLOBAL_RGB, "skew")), ("global seq gap", (GLOBAL_RGB, "seq_gap")),
             ("abort", None), ("clean", None)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fake")
    f.add_argument("--out", type=Path, default=WORK / "lerobot" / "multiview_fake")
    f.add_argument("--episodes", type=int, default=2)
    f.add_argument("--frames", type=int, default=30)
    f.add_argument("--fps", type=int, default=15)
    f.add_argument("--action", choices=("fake_request", "delivered"), default="fake_request")
    f.add_argument("--faults", action="store_true", help="7 attempts: clean, drop, reuse, skew, seq gap, abort, clean")
    r = sub.add_parser("replay")
    r.add_argument("--out", type=Path, default=WORK / "lerobot" / "multiview_replay")
    r.add_argument("--replay", type=Path, required=True)
    r.add_argument("--episode", type=int, default=0)
    r.add_argument("--frames", type=int, default=None, help="default: whole episode")
    r.add_argument("--local-key", default=None)
    r.add_argument("--global-key", default=None)
    r.add_argument("--fps", type=int, default=None, help="default: replay dataset fps")
    v = sub.add_parser("verify")
    v.add_argument("--root", type=Path, required=True)
    v.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.cmd == "verify":
        rep = verify(args.root)
        text = json.dumps(rep, indent=2, ensure_ascii=False, default=str)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text)
        print(text)
        sys.exit(0 if rep["status"] == "pass" else 1)

    if args.cmd == "fake":
        plan = DEMO_PLAN if args.faults else [("clean", None)] * args.episodes
        robot, sources, _ = fake_rig(args.action)
        cfg = RecorderConfig(fps=args.fps, action_label="delivered" if args.action == "delivered" else "fake_request")
        rec = MultiViewRecorder(args.out, robot, sources, cfg,
                                notes={"plan": [k for k, _ in plan], "fault_step": args.frames // 2})
        src = FakeActionSource()
        for i, (kind, fault) in enumerate(plan):
            act = src
            if fault:
                inject_fault(sources, fault[0], fault[1], args.frames // 2)
            if kind == "abort":
                def act(obs, step, _n=args.frames // 2):
                    if step == _n:
                        raise EpisodeAbort("operator abort (demo)")
                    return src(obs, step)
            res = rec.record_episode(args.frames, "synthetic two-view recorder check (not robot data)", act)
            print(f"attempt {i} [{kind}] accepted={res.accepted} episode={res.episode_index} reasons={res.reasons}")
    else:
        robot, sources, act, length, notes = replay_rig(args.replay, args.episode, args.local_key, args.global_key,
                                                         args.frames)
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        fps = args.fps or LeRobotDataset(f"local/{args.replay.name}", root=args.replay).fps
        rec = MultiViewRecorder(args.out, robot, sources, RecorderConfig(fps=fps, action_label="replay_request"), notes=notes)
        res = rec.record_episode(length, "replay of a past episode (not delivered)", act)
        print(f"accepted={res.accepted} episode={res.episode_index} reasons={res.reasons}")
    rec.finalize()
    print(f"{args.out}: episodes={rec.ds.num_episodes} frames={rec.ds.num_frames}")


if __name__ == "__main__":
    main()
