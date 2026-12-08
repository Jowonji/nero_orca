#!/usr/bin/env python3
"""Mirror the real Nero arm / Orca hand in the MuJoCo viewer (read-only).

Nothing is enabled or commanded, enforced in the SDKs: shadow uses ``hardware.ReadOnlyAgxNero``
(CAN transmit blocked) and ``hardware.ReadOnlyOrcaHand`` (only Feetech PING/READ/SYNC_READ packets
leave the port; no torque/mode/config write on connect, close or error). The Orca needs a calibrated
Feetech config, e.g. ``--orca-model-path config/orcahand_right/config.yaml``; anything else is refused
before connecting. The hand is shown only from complete, valid readings (inside the calibrated motor
range and joint ROM): an invalid first reading stops before the viewer opens, and any invalid reading
while mirroring (failed read on any joint, out of range) stops the mirror without drawing it.
Use it to check that model and robot agree:
move the arm by hand (or with its own tools) and compare the viewer. The
translucent ghost shows the rest pose, and the terminal prints real − rest per
joint. A joint that moves the wrong way needs ``NERO_JOINT_SIGN`` in
``hardware.py``; a constant gap at a known pose needs ``NERO_JOINT_OFFSET``.

    # CAN up first:  sudo ip link set can0 up type can bitrate 1000000
    ../orca_teleop/.venv/bin/python mirror_real.py                 # Nero + Orca
    ../orca_teleop/.venv/bin/python mirror_real.py --orca sim      # Nero only
    ../orca_teleop/.venv/bin/python mirror_real.py --nero sim      # Orca only
    ../orca_teleop/.venv/bin/python mirror_real.py --fake          # no hardware, demo motion
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import threading
import time
from pathlib import Path

import numpy as np
from orca_core import OrcaHandConfig

from combined_sink import NERO_JOINT_IDS, CombinedNeroOrcaSink, HandFeedbackInvalid, _orca_core_config_path
from hardware import FakeNero, FakeOrca, format_orca_issue
from limits import REST_QPOS


class OrcaReadbackInvalid(SystemExit):
    """The Orca reading is not a valid real pose: the mirror stops instead of showing it."""


def _check_orca(sink: CombinedNeroOrcaSink, first: bool) -> None:
    """Stop on any Orca reading that is not a complete, valid pose (failed read on any joint, out of
    range, conversion anomaly): the mirror never shows a held or default hand pose as the real hand.
    The sink (``strict_hand_feedback``) has already left such a reading out of the mirror."""
    issues = sink.orca_readback_issues
    problem = getattr(sink, "hand_feedback_error", None)
    if issues or problem:
        lines = ("\n  ".join(format_orca_issue(info) for info in issues.values()) if issues
                 else str(problem).strip())
        raise OrcaReadbackInvalid(
            f"Orca readback INVALID ({'first reading' if first else 'while mirroring'}): mirror stopped, "
            f"nothing was written to the hand.\n  {lines}")


class MirrorViewerError(RuntimeError):
    """The viewer thread (its idle hardware refresh) failed: the mirror stops with that error."""


def _check_viewer(sink: CombinedNeroOrcaSink) -> None:
    err = getattr(sink, "viewer_error", None)
    if err is not None:
        raise MirrorViewerError(f"mirror viewer stopped on an error ({err!r}); nothing was written to the hand") from err


class OrcaEvidenceWriter:
    """``--orca-evidence``: every Orca reading (valid or not, incl. the first) as one JSON line, all 17
    motors with the same ``seq`` / monotonic time. A new local file only: an existing path is refused."""

    SCHEMA = "orca_readback_evidence/1"

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "x", encoding="utf-8")  # never overwrite an existing log
        self._lock = threading.Lock()
        self.samples = 0

    def header(self, config) -> None:
        calib = Path(config.calibration_path)
        self._write({"type": "header", "schema": self.SCHEMA, "t_wall": time.time(), "t_mono": time.monotonic(),
                     "config_path": str(config.config_path), "calibration_path": str(calib),
                     "calibration_sha256": hashlib.sha256(calib.read_bytes()).hexdigest(),
                     "motor_ids": [int(m) for m in config.motor_ids]})

    def sample(self, sample: dict) -> None:
        self._write({"type": "sample", **sample})
        self.samples += 1

    def _write(self, record: dict) -> None:
        with self._lock:
            if self._file.closed:
                return
            self._file.write(json.dumps(record, allow_nan=False) + "\n")
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            self._file.close()


class _WavingFakeNero(FakeNero):
    """Fake arm that sways joints 1 and 4 around rest so the mirror visibly moves."""

    def read_q(self):
        t = time.monotonic()
        q = np.array(REST_QPOS, dtype=np.float64)
        q[0] += 0.4 * math.sin(0.8 * t)
        q[3] += 0.3 * math.sin(0.5 * t)
        return q, t


def _print_table(sink: CombinedNeroOrcaSink, show_hand: bool) -> None:
    state = sink.joint_state()
    ids = sink.joint_ids
    rest = np.degrees(REST_QPOS)
    lines = ["joint        real(deg)  rest(deg)  real-rest"]
    for i, name in enumerate(NERO_JOINT_IDS):
        lines.append(f"{name:12s} {state[i]:9.2f} {rest[i]:10.2f} {state[i] - rest[i]:10.2f}")
    if show_hand:
        hand = "  ".join(f"{jid}={state[i]:.0f}" if math.isfinite(float(state[i])) else f"{jid}=INVALID"
                         for i, jid in enumerate(ids) if i >= 7)
        lines.append(f"orca: {hand}")
        for info in sink.orca_readback_issues.values():
            lines.append(f"  {format_orca_issue(info)}")
    print("\n".join(lines) + "\n", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nero", choices=["shadow", "sim"], default="shadow")
    parser.add_argument("--orca", choices=["shadow", "sim"], default="shadow")
    parser.add_argument("--nero-can", default="can0", help="SocketCAN channel (default can0)")
    parser.add_argument("--orca-model-path", default=None, help="orca_core hand model dir")
    parser.add_argument("--print-hz", type=float, default=2.0)
    parser.add_argument("--fake", action="store_true", help="fake devices, no hardware needed")
    parser.add_argument("--orca-evidence", metavar="NEW.jsonl", default=None,
                        help="local diagnostic output: every Orca reading (17 motors, raw ticks, seq, monotonic "
                             "time) as JSON lines; must be a new file")
    args = parser.parse_args(argv)
    if args.orca_evidence and (args.orca == "sim" or args.fake):
        parser.error("--orca-evidence needs the hardware Orca (shadow, not --fake)")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    nero_device = orca_device = None
    if args.fake:
        cfg = OrcaHandConfig.from_config_path(config_path=str(_orca_core_config_path("right")))
        nero_device = _WavingFakeNero()
        orca_device = FakeOrca(cfg, {jid: float(v) for jid, v in cfg.neutral_position.items()})

    sink = CombinedNeroOrcaSink(
        nero_output=args.nero,
        orca_output=args.orca,
        nero_can=args.nero_can,
        orca_model_path=args.orca_model_path,
        nero_device=nero_device if args.nero != "sim" else None,
        orca_device=orca_device if args.orca != "sim" else None,
        show_viewer=True,
        strict_hand_feedback=args.orca != "sim",  # no default/held hand pose shown as the real hand
    )
    period = 1.0 / max(args.print_hz, 0.1)
    evidence = None
    if args.orca_evidence:
        try:
            evidence = OrcaEvidenceWriter(args.orca_evidence)
        except FileExistsError:
            raise SystemExit(f"--orca-evidence {args.orca_evidence}: file exists (never overwritten)") from None
        evidence.header(sink._orca.config)
        if not sink.set_orca_sample_callback(evidence.sample):
            evidence.close()
            raise SystemExit("--orca-evidence: this Orca device provides no readback samples")
        print(f"Orca readback evidence -> {evidence.path}")
    try:  # close() also after a partial connect: it releases what was opened, writes nothing
        try:
            sink.connect()
        except HandFeedbackInvalid:
            _check_orca(sink, first=True)  # the per-joint diagnostics
            raise
        _check_orca(sink, first=True)
        if not sink.viewer_running:
            raise SystemExit("MuJoCo viewer did not open (DISPLAY set?)")
        print("Mirroring real joints (read-only). Close the viewer or Ctrl+C to stop.\n")
        while sink.viewer_running:
            _check_viewer(sink)
            sink.refresh()
            _check_orca(sink, first=False)
            _print_table(sink, show_hand=args.orca != "sim")
            time.sleep(period)
        _check_viewer(sink)  # the viewer thread stopped on an error (not a user close)
        _check_orca(sink, first=False)
    except KeyboardInterrupt:
        pass
    finally:
        sink.close()
        if evidence is not None:
            evidence.close()
            print(f"Orca readback evidence: {evidence.samples} sample(s) in {evidence.path}")


if __name__ == "__main__":
    main()
