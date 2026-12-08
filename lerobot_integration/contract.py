"""NERO 7 + ORCA 17 LeRobot data contract (D1-L1-OFFLINE-01).

State / action vector (24, float32, degrees), index order fixed:

    0..6   nero_joint1..7   NERO model-frame joint angle, deg
                            (model_q = NERO_JOINT_SIGN * real_q + NERO_JOINT_OFFSET, hardware.py)
    7..23  ORCA joints      orca_core joint space, deg, order = OrcaHandConfig.joint_ids

The names equal the October 2026 datasets (``combined_sink.CombinedNeroOrcaSink``), so old and
new data share one state/action layout. Units differ from the device APIs only for NERO
(pyAgxArm uses rad; this contract and the datasets use deg).

Semantics (ROADMAP "LeRobot 구조"):

- ``observation.state``: measured hardware feedback only. Never a simulated or commanded value.
  A joint without a valid reading is NaN and the frame is marked invalid (see ``ObservationMeta``).
  Invalid = missing, non-finite, stale NERO feedback (older than ``NERO_FEEDBACK_TIMEOUT``) or an
  ORCA joint flagged by the readback validator; the read value of such a joint is not returned.
- ``action``: what the existing safety path actually delivered, after its filters. A joint that
  was not delivered (no-send, shadow, hold) is NaN. The request before filtering and the reason
  for not delivering are kept in the dispatch record (``DispatchRecord``), not in ``action``.

Timebase: ``time.monotonic()`` of the Ubuntu control PC, in seconds. Every stamp in
``ObservationMeta`` / ``DispatchRecord`` uses it. LeRobot's ``timestamp`` column stays the
frame index / fps (the recorder's sample clock) and is linked to these stamps by frame index.
Camera stamps are the host monotonic time at which ``async_read()`` returned the frame, not the
sensor capture / exposure time; capture-time verification is still open.

Cameras (D18, ROADMAP): two RGB views, one video per view.

    observation.images.global_rgb   ZED2i, left RGB eye, whole workcell
    observation.images.local_rgb    Orbbec Gemini fixed on the workbench, ORCA hand / object close-up

The H x W below are the provisional storage sizes; the device modes and SDK time bases are not
measured yet (RESEARCH_CONTEXT). Change them here only, together with the dataset version.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NERO_JOINTS: tuple[str, ...] = tuple(f"nero_joint{i}" for i in range(1, 8))
ORCA_JOINTS: tuple[str, ...] = (
    "wrist",
    "thumb_cmc",
    "thumb_abd",
    "thumb_mcp",
    "thumb_dip",
    "index_abd",
    "index_mcp",
    "index_pip",
    "middle_abd",
    "middle_mcp",
    "middle_pip",
    "ring_abd",
    "ring_mcp",
    "ring_pip",
    "pinky_abd",
    "pinky_mcp",
    "pinky_pip",
)
JOINT_NAMES: tuple[str, ...] = NERO_JOINTS + ORCA_JOINTS
N_JOINTS = len(JOINT_NAMES)  # 24
UNITS = {name: "deg" for name in JOINT_NAMES}

GLOBAL_RGB = "global_rgb"
LOCAL_RGB = "local_rgb"
OBS_STATE = "observation.state"
ACTION = "action"


@dataclass(frozen=True)
class CameraSpec:
    key: str  # robot observation key; dataset key is observation.images.<key>
    device: str
    role: str
    height: int
    width: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.height, self.width, 3)

    @property
    def dataset_key(self) -> str:
        return f"observation.images.{self.key}"


CAMERAS: tuple[CameraSpec, ...] = (
    CameraSpec(GLOBAL_RGB, "ZED2i (left RGB)", "global: whole workcell and robot", 360, 640),
    CameraSpec(LOCAL_RGB, "Orbbec Gemini (RGB)", "local: fixed near ORCA hand / object", 480, 640),
)
CAMERA_BY_KEY = {c.key: c for c in CAMERAS}

# D1 multiview recordings (multiview.py) add one non-policy column; the October one-view data has none.
TIMING_KEY = "timing.monotonic_s"  # no "observation." / "action" prefix: never a policy input
TIMING_NAMES: tuple[str, ...] = (
    "obs_request", "obs_done", "nero_stamp", "orca_read_mid",
    "global_host_receive", "local_host_receive", "global_device_capture", "local_device_capture",
    "action_request", "action_done",
)

# A D1 recording is usable only after MultiViewRecorder.finalize() succeeded: recording.json
# "status" goes "recording" -> "complete". Save / finalize failure, a killed process or a crash leave
# it "recording" / "save_failed" / "finalize_failed", and every loading entry point refuses it.
D1_SIDECAR = "meta/d1_multiview"
D1_COMPLETE = "complete"
D1_TERMINAL = (D1_COMPLETE, "save_failed", "finalize_failed")  # final: never changed once written


def d1_problems(root) -> tuple[bool, list[str]]:
    """(is_d1, reasons the D1 recording must not be loaded). Reads JSON only, never the data.

    D1 = has the timing column or the D1 sidecar. Anything else (October one-view, earlier fake
    two-view) is not D1 and is returned unchanged as (False, [])."""
    import json
    from pathlib import Path

    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    timing = info.get("features", {}).get(TIMING_KEY)
    side = root / D1_SIDECAR
    if timing is None and not side.exists():
        return False, []
    problems = []
    if (timing is None or timing.get("dtype") != "float64" or list(timing.get("shape", [])) != [len(TIMING_NAMES)]
            or timing.get("names") != list(TIMING_NAMES)):
        problems.append(f"{TIMING_KEY}: missing or not float64 shape [{len(TIMING_NAMES)}] with the contract TIMING_NAMES")
    try:
        rec = json.loads((side / "recording.json").read_text())
    except (OSError, ValueError) as exc:
        return True, problems + [f"{D1_SIDECAR}/recording.json unreadable ({type(exc).__name__})"]
    if rec.get("status") != D1_COMPLETE:
        problems.append(f"recording status {rec.get('status')!r}, not {D1_COMPLETE!r} (not finalized: incomplete)")
    for k in ("save_failed", "finalize_failed"):  # a failure on record is never cleared by a later status
        if rec.get(k):
            problems.append(f"recording.json {k}: failure on record, not usable")
    att = side / "attempts.jsonl"
    bad = []
    if not att.exists():
        if rec.get("attempts"):
            problems.append(f"{D1_SIDECAR}/attempts.jsonl missing ({rec['attempts']} attempts recorded)")
    else:
        try:
            bad = [a.get("attempt") for a in map(json.loads, filter(str.strip, att.read_text().splitlines()))
                   if a.get("save_error")]
        except (OSError, ValueError) as exc:
            problems.append(f"{D1_SIDECAR}/attempts.jsonl unreadable ({type(exc).__name__})")
    if bad:
        problems.append(f"attempts.jsonl: save_episode failed at attempt(s) {bad}, not usable")
    if rec.get("accepted_episodes") != info.get("total_episodes"):
        problems.append("recording.json accepted_episodes != info.json total_episodes")
    return True, problems


def require_usable(root) -> None:
    """Raise before any loader touches an incomplete / invalid D1 recording; non-D1 data passes."""
    _, problems = d1_problems(root)
    if problems:
        raise ValueError(f"{root}: D1 recording not usable, not loaded: {problems}")

# Robot-side features in LeRobot's flat ``Robot`` convention (one float per joint key).
ROBOT_STATE_FEATURES: dict[str, type] = {name: float for name in JOINT_NAMES}
ROBOT_ACTION_FEATURES: dict[str, type] = {name: float for name in JOINT_NAMES}


def dataset_features(cameras: tuple[CameraSpec, ...] = CAMERAS) -> dict[str, dict]:
    """LeRobotDataset ``features`` for the new contract (policy inputs + target only)."""
    feats: dict[str, dict] = {
        OBS_STATE: {"dtype": "float32", "shape": (N_JOINTS,), "names": list(JOINT_NAMES)},
        ACTION: {"dtype": "float32", "shape": (N_JOINTS,), "names": list(JOINT_NAMES)},
    }
    for cam in cameras:
        feats[cam.dataset_key] = {
            "dtype": "video",
            "shape": cam.shape,
            "names": ["height", "width", "channels"],
        }
    return feats


def vector_from_dict(values: dict[str, float]) -> np.ndarray:
    """Dict keyed by joint name → (24,) float64 in contract order; a missing key is NaN."""
    return np.array([float(values.get(n, np.nan)) for n in JOINT_NAMES], dtype=np.float64)


def dict_from_vector(vec) -> dict[str, float]:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.shape != (N_JOINTS,):
        raise ValueError(f"expected {N_JOINTS} values, got shape {arr.shape}")
    return {n: float(v) for n, v in zip(JOINT_NAMES, arr)}


@dataclass
class ObservationMeta:
    """Validity and timing of one ``get_observation`` (monotonic seconds)."""

    t_request: float
    t_done: float
    nero_stamp: float | None  # device read time of the NERO feedback in use
    nero_age_s: float | None
    orca_read_start: float | None
    orca_read_end: float | None
    image_stamps: dict[str, float | None] = field(default_factory=dict)  # async_read() return time, not capture
    joint_valid: np.ndarray = field(default_factory=lambda: np.zeros(N_JOINTS, dtype=bool))
    image_valid: dict[str, bool] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return bool(self.joint_valid.all()) and all(self.image_valid.values()) and not self.problems


@dataclass
class DispatchRecord:
    """One ``send_action``: request, what the safety path delivered, and why not (monotonic s)."""

    t_request: float
    t_done: float
    mode: str  # "no_send" | "delegate"
    requested: np.ndarray  # (24,) deg, as given by the caller (policy / teleop)
    delivered: np.ndarray  # (24,) deg, NaN where nothing was sent
    nero_status: str  # sent | not_sent | held | rejected
    orca_status: str
    reasons: list[str] = field(default_factory=list)


if __name__ == "__main__":  # shell gate: python -m lerobot_integration.contract <dataset root>
    import sys

    try:
        require_usable(sys.argv[1])
    except (OSError, ValueError) as exc:
        sys.exit(f"ERROR: {exc}")
