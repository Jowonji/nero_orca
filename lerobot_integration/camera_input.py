"""Recorder camera input checks (C1 follow-up 3 and 5): node choice, colour preflight, start gate.

Evidence (datasets/c1/c1_20261209_155705, README §7 and 07_node_fix): after pyorbbecsdk closed,
uvcvideo did not rebind the Gemini RGB streaming interface; the RGB node vanished and the by-id
``index0`` link pointed at the left IR node (GREY). An index or by-id path is therefore not a
sensor identity. A node is accepted here only if

    its USB interface name (sysfs ``device/interface``, = sensor type) contains the rule's text,
    it lists the rule's Pixel Format (``v4l2-ctl --list-formats``), and
    it is the only node that does (0 or 2+ candidates -> refused, with the node table).

The camera the operator opened must resolve to that node (an integer index is refused). Before
recording, ``preflight`` reads a few frames per device view and refuses a non-colour (IR / Depth
rendered as grey: all channels equal), flat, wrongly shaped or repeated frame. C1 measured mean
chroma (|R-G|+|G-B|)/2 of 4.7-6.5 (Gemini RGB) and 15-20 (ZED) against 0.000 for the IR node; the
threshold 1.0 is the C1 ``is_colour`` rule.

Start gate: LeRobot's ``OpenCVCamera`` keeps only the latest frame and a "new frame" flag that
stays set until someone reads. ``LeRobotCameraSource`` stamps a frame with the time ``async_read``
returned, so a frame captured long before the episode (e.g. last frame before a camera stall,
still flagged new) reads as fresh and passes the robot's image-age gate. ``FreshCameraSource``
takes the frame and its capture stamp together under the camera's lock and, after
``begin(t)``, discards frames captured before ``t`` and refuses one older than ``max_age_s``.

Opening cameras, listing formats and reading sysfs touch only what the caller passes; tests use a
fake sysfs tree and fake cameras.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .contract import GLOBAL_RGB, LOCAL_RGB

SYSFS_V4L = "/sys/class/video4linux"
MIN_CHROMA = 1.0  # C1 is_colour: RGB 4.7-20, IR 0.000
MIN_STD = 2.0  # a flat frame (capped lens, black) is not a usable view


class NodeSelectionError(RuntimeError):
    """No unique node of the required sensor type and Pixel Format, or the camera is not on it."""


class CameraPreflightError(RuntimeError):
    """A device view did not give fresh colour frames of the expected shape before recording."""


@dataclass(frozen=True)
class NodeRule:
    interface: str  # substring of the USB interface name (sensor type)
    fourcc: str  # Pixel Format the node must list
    serial: str | None = None  # optional USB serial (several cameras of one model)


# Interface names as recorded in C1 (README §2, 07_node_fix). IR nodes of the Gemini are named
# "Depth Camera" / "monol" / "monor" and list GREY / Z16 / BA81, never YUYV.
DEFAULT_RULES: dict[str, NodeRule] = {
    GLOBAL_RGB: NodeRule("ZED 2i", "YUYV"),
    LOCAL_RGB: NodeRule("Gemini 335 RGB Camera", "YUYV"),
}


@dataclass(frozen=True)
class VideoNode:
    path: str  # /dev/videoN
    interface: str
    formats: tuple[str, ...]
    serial: str | None = None


def v4l2_formats(dev: str) -> tuple[str, ...]:
    """Pixel Formats a node lists (``v4l2-ctl --list-formats``); () for metadata nodes or errors."""
    try:
        out = subprocess.run(["v4l2-ctl", "-d", dev, "--list-formats"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(part.split("'")[1] for part in out.splitlines() if part.count("'") >= 2)


def _read(p: Path) -> str | None:
    try:
        return p.read_text().strip()
    except OSError:
        return None


def list_nodes(sysfs: str | Path = SYSFS_V4L, dev_dir: str = "/dev",
               list_formats: Callable[[str], tuple[str, ...]] = v4l2_formats) -> list[VideoNode]:
    nodes = []
    for v in sorted(Path(sysfs).glob("video*"), key=lambda p: int(p.name[5:]) if p.name[5:].isdigit() else -1):
        dev = os.path.join(dev_dir, v.name)
        iface = _read(v / "device" / "interface") or ""
        serial = _read(v / "device" / ".." / "serial")
        nodes.append(VideoNode(dev, iface, tuple(list_formats(dev)), serial))
    return nodes


def _table(nodes: list[VideoNode]) -> str:
    return "; ".join(f"{n.path}: {n.interface or '?'} [{' '.join(n.formats) or '-'}]" for n in nodes) or "no nodes"


def select_node(nodes: list[VideoNode], rule: NodeRule) -> VideoNode:
    hits = [n for n in nodes if rule.interface in n.interface and rule.fourcc in n.formats
            and (rule.serial is None or n.serial == rule.serial)]
    if len(hits) != 1:
        raise NodeSelectionError(f"{len(hits)} node(s) match interface {rule.interface!r} + {rule.fourcc}"
                                 f"{f' + serial {rule.serial}' if rule.serial else ''} (exactly 1 needed). "
                                 f"Nodes: {_table(nodes)}")
    return hits[0]


def camera_node_path(camera: Any) -> str:
    """The node a LeRobot camera was opened on; an integer index is refused (no sensor identity)."""
    target = getattr(getattr(camera, "config", None), "index_or_path", None)
    if target is None:
        target = getattr(camera, "index_or_path", None)
    if isinstance(target, (int, np.integer)) or target is None:
        raise NodeSelectionError(f"camera opened by index {target!r}; open it by the selected /dev/videoN path")
    return os.path.realpath(str(target))


def check_camera_node(camera: Any, node: VideoNode, fourcc: str | None = None) -> None:
    got = camera_node_path(camera)
    if got != os.path.realpath(node.path):
        raise NodeSelectionError(f"camera is on {got}, the {node.interface!r} node is {node.path}")
    cfg_fourcc = getattr(getattr(camera, "config", None), "fourcc", None)
    if fourcc and cfg_fourcc not in (None, fourcc):
        raise NodeSelectionError(f"camera requests Pixel Format {cfg_fourcc}, rule needs {fourcc}")


# ----------------------------------------------------------------------------- frame checks


def chroma(img: np.ndarray, step: int = 4) -> float:
    x = np.asarray(img)[::step, ::step].astype(np.int16)
    return float((np.abs(x[..., 0] - x[..., 1]).mean() + np.abs(x[..., 1] - x[..., 2]).mean()) / 2)


def is_grey(img: np.ndarray, step: int = 4) -> bool:
    """All sampled pixels have R = G = B: a single-channel (IR / Depth / GREY) node converted to 3 channels."""
    x = np.asarray(img)[::step, ::step]
    return bool(np.array_equal(x[..., 0], x[..., 1]) and np.array_equal(x[..., 1], x[..., 2]))


def structure_problems(img: Any, shape: tuple[int, ...] | None = None) -> list[str]:
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        desc = f"{type(img).__name__} {getattr(img, 'dtype', '')} {getattr(img, 'shape', '')}"
        return [f"not an HxWx3 uint8 frame ({desc.strip()})"]
    if shape is not None and tuple(img.shape) != tuple(shape):
        return [f"shape {tuple(img.shape)} != {tuple(shape)}"]
    return []


def frame_problems(img: Any, shape: tuple[int, ...] | None = None, min_chroma: float = MIN_CHROMA,
                   min_std: float = MIN_STD) -> list[str]:
    """Preflight rule for one frame (scene set up, lens clear)."""
    p = structure_problems(img, shape)
    if p:
        return p
    if is_grey(img):
        p.append("grey frame (R=G=B): IR / Depth / GREY node, not RGB")
    elif chroma(img) <= min_chroma:
        p.append(f"chroma {chroma(img):.3f} <= {min_chroma} (not a colour view)")
    if float(np.asarray(img)[::4, ::4].std()) < min_std:
        p.append("flat frame (black / covered / no image)")
    return p


def preflight(sources: dict[str, Any], frames: int = 5, shapes: dict[str, tuple] | None = None,
              min_chroma: float = MIN_CHROMA, min_std: float = MIN_STD) -> dict:
    """Read ``frames`` frames from each ``TimedSource``; raise ``CameraPreflightError`` on any problem.

    Each frame must read without error, pass ``frame_problems`` and differ from the previous one
    (seq advanced or a new digest). Returns the per-view report (kept in recording.json).
    """
    import hashlib

    report, bad = {}, []
    for key, src in sources.items():
        rows, last = [], None
        for i in range(frames):
            try:
                img, _ = src.read()
            except Exception as exc:  # a read failure before recording refuses the camera
                rows.append({"read": i, "problems": [f"read failed: {type(exc).__name__}: {exc}"]})
                bad.append(f"{key}: read {i} failed ({exc})")
                break
            f = src.last
            probs = frame_problems(img, (shapes or {}).get(key), min_chroma, min_std)
            ident = f.seq if f is not None and f.seq is not None else \
                hashlib.blake2b(np.ascontiguousarray(img).tobytes(), digest_size=8).hexdigest()
            if last is not None and ident == last:
                probs.append("frame repeated (no new frame)")
            last = ident
            ok_img = not structure_problems(img)
            rows.append({"read": i, "chroma": round(chroma(img), 3) if ok_img else None,
                         "std": round(float(img[::4, ::4].std()), 2) if ok_img else None,
                         "shape": list(getattr(img, "shape", [])), "problems": probs})
            bad += [f"{key}: read {i}: {p}" for p in probs]
        report[key] = {"frames": rows, "node": asdict(src.node) if getattr(src, "node", None) else None}
    report["passed"] = not bad
    report["problems"] = bad
    if bad:
        raise CameraPreflightError("camera preflight refused: " + "; ".join(bad[:6]) +
                                   (f" (+{len(bad) - 6} more)" if len(bad) > 6 else ""))
    return report


# ----------------------------------------------------------------------------- start gate


class FreshCameraSource:
    """``RgbSource`` on a connected LeRobot ``OpenCVCamera`` that knows when each frame was captured.

    Takes ``latest_frame`` and ``latest_timestamp`` (``time.perf_counter`` when the camera's read
    thread got the frame) together under ``frame_lock``, then clears ``new_frame_event`` exactly
    like ``async_read``. A frame older than ``max_age_s`` at read is an error (frame missing).

    First valid frame of an episode: ``begin(t)`` (monotonic, episode start) makes the source
    discard, and wait past, frames captured before ``t - max_age_s`` (left over from a stall,
    too old to be valid at any step) instead of failing step 0 on them. A fresh frame captured
    just before ``t`` is used as at any other step: waiting for one captured after ``t`` would
    delay step 0 by up to a camera period (67 ms at 15 fps) and break the camera-state skew limit.
    The recorder also refuses a step-0 frame identical to the last pre-start frame (reuse).
    The returned host stamp is the read time, as before (``ObservationMeta.image_stamps``).

    Limit: the capture stamp is when the read thread dequeued the frame, not the V4L2 buffer
    time. Frames that waited in the kernel queue (reader stall) look fresh here; LeRobot reads
    continuously, so the queue is drained between episodes (C1 backlog came from a script that
    read once and then waited).
    """

    seq_contract = "none"

    def __init__(self, camera: Any, crop: str | None = None, max_age_s: float = 0.2,
                 timeout_s: float = 0.2) -> None:
        if crop not in (None, "left_half"):
            raise ValueError(f"unknown crop {crop!r}")
        for attr in ("frame_lock", "new_frame_event", "latest_frame", "latest_timestamp"):
            if not hasattr(camera, attr):
                raise TypeError(f"camera has no {attr!r}: capture time unavailable, use a LeRobot OpenCVCamera")
        self.camera, self.crop = camera, crop
        self.max_age_s, self.timeout_s = max_age_s, timeout_s
        self.not_before: float | None = None
        self.discarded_before_begin = 0

    def begin(self, t_monotonic: float) -> None:
        """Episode start: frames captured before ``t_monotonic - max_age_s`` are discarded."""
        self.not_before = t_monotonic - self.max_age_s
        self.discarded_before_begin = 0

    def read(self) -> tuple[np.ndarray, float]:
        cam = self.camera
        deadline = time.monotonic() + self.timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not cam.new_frame_event.wait(timeout=remaining):
                raise TimeoutError(f"no new frame within {self.timeout_s:.3f}s"
                                   f"{' after begin' if self.not_before is not None else ''}")
            with cam.frame_lock:
                frame, ts = cam.latest_frame, cam.latest_timestamp
                cam.new_frame_event.clear()
            now_m, now_p = time.monotonic(), time.perf_counter()
            if frame is None or ts is None:
                raise RuntimeError("camera flagged a new frame but holds none")
            captured = now_m - (now_p - ts)  # perf_counter stamp on the monotonic clock
            if self.not_before is not None and captured < self.not_before:
                self.discarded_before_begin += 1  # stale left-over from before the episode
                continue
            age = now_m - captured
            if age > self.max_age_s:
                raise RuntimeError(f"stale frame: captured {age * 1e3:.0f} ms ago (max {self.max_age_s * 1e3:.0f} ms)")
            img = np.asarray(frame)
            if self.crop == "left_half":
                img = img[:, : img.shape[1] // 2]
            return img, now_m
