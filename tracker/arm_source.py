"""Calibrated VIVE tracker → Nero arm input (``CombinedNeroOrcaSink`` robot-frame path).

Every tick takes ``VutClient.latest_valid(require="position")``:

- valid (TrackingStatus.POSE, fresh): the wrist point and orientation in the base frame
  (``TrackerCalibration.wrist_in_base``, unscaled, unanchored) go to ``sink.update_robot_pose``
  together with the client's ``valid_epoch``;
- anything else (Lost, Rotation only, Off, unconfirmed raw states such as 18/19/20, stale, not
  connected, wrong tracker): ``sink.invalidate_arm_input()``, so the arm holds and re-anchors on the
  next valid sample. Rotation only is a hold for orientation too: P1 measured up to 20° of
  orientation drift while the tracker sat still in that state.

The arm IK re-anchors on every epoch change and after every invalidation, then holds for
``arm_ik.ROBOT_FRAME_HOLD_S`` while the tracker settles; this module adds no filtering, scaling or
anchoring of its own.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Protocol

import numpy as np

from tracker.calibration import TrackerCalibration
from tracker.vut_client import DEFAULT_MAX_AGE_S, TrackerPose

logger = logging.getLogger(__name__)


class _Client(Protocol):
    def latest_valid(self, device_id=None, serial=None, max_age_s=DEFAULT_MAX_AGE_S,
                     require="position") -> TrackerPose | None: ...


class _Sink(Protocol):
    def update_robot_pose(self, xyz_base: np.ndarray, rot_base: np.ndarray | None, epoch: int) -> None: ...
    def invalidate_arm_input(self) -> None: ...


def check_state18_policy(accept_state18: bool, *outputs: str) -> None:
    """Raw state 18 may count as tracking only when nothing real is driven (P1 safety policy)."""
    if accept_state18 and any(mode != "sim" for mode in outputs):
        raise ValueError(
            "accept_state18 rests on an unconfirmed reading of the 0x10 flag: allowed with "
            f"sim outputs only, got {outputs}"
        )


class TrackerArmSource:
    def __init__(
        self,
        client: _Client,
        calibration: TrackerCalibration,
        sink: _Sink,
        serial: str | None = None,
        max_age_s: float = DEFAULT_MAX_AGE_S,
        use_orientation: bool = True,
    ) -> None:
        self._client = client
        self._calib = calibration
        self._sink = sink
        self._serial = serial or calibration.serial or None
        self._max_age_s = float(max_age_s)
        self._use_orientation = bool(use_orientation)
        self.valid = False
        self.last_epoch: int | None = None
        self.last_base_xyz: np.ndarray | None = None
        self.counts = {"valid": 0, "invalid": 0, "invalidations": 0, "epoch_changes": 0}

    def step(self) -> bool:
        """One tick; returns whether a valid sample was forwarded."""
        pose = self._client.latest_valid(serial=self._serial, max_age_s=self._max_age_s, require="position")
        if pose is not None and self._calib.serial and pose.serial and pose.serial != self._calib.serial:
            logger.error("tracker %s is not the calibrated one (%s); holding", pose.serial, self._calib.serial)
            pose = None
        if pose is None:
            self._sink.invalidate_arm_input()
            self.counts["invalid"] += 1
            if self.valid:
                self.counts["invalidations"] += 1
                logger.warning("tracker input invalid: arm holds, re-anchors on recovery")
            self.valid = False
            return False
        xyz, rot = self._calib.wrist_in_base(pose.position, pose.orientation)
        if self.last_epoch is not None and pose.valid_epoch != self.last_epoch:
            self.counts["epoch_changes"] += 1
            logger.info("tracker valid epoch %s -> %s: arm re-anchors", self.last_epoch, pose.valid_epoch)
        if not self.valid:
            logger.info("tracker input valid (epoch %d)", pose.valid_epoch)
        self._sink.update_robot_pose(xyz, rot if self._use_orientation else None, pose.valid_epoch)
        self.valid = True
        self.last_epoch = pose.valid_epoch
        self.last_base_xyz = xyz
        self.counts["valid"] += 1
        return True

    def run(self, stop: threading.Event, hz: float = 100.0) -> None:
        period = 1.0 / hz
        while not stop.is_set():
            t0 = time.monotonic()
            try:
                self.step()
            except Exception:
                logger.exception("tracker arm source step failed; holding")
                self._sink.invalidate_arm_input()
                self.valid = False
            stop.wait(max(0.0, period - (time.monotonic() - t0)))
