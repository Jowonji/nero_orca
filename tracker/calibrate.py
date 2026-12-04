#!/usr/bin/env python3
"""Interactive tracker → Nero base calibration (no robot is driven).

Needs VIVE Hub running with the tracker worn and READY. Each step prompts in the terminal and
measures when you press Enter, so you control the timing. Results are merged into
``~/.config/nero_orca/tracker.yaml`` (outside the repository; ``--config`` to change).

    PY=../orca_teleop/.venv/bin/python
    $PY -m tracker.calibrate pivot      # palm fixed, forearm rotates about the wrist → mount offset (do first)
    $PY -m tracker.calibrate yaw        # X/Y line moves of the wrist point → heading of the map vs the robot
    $PY -m tracker.calibrate neutral    # hand in the neutral pose → stored for diagnostics
    $PY -m tracker.calibrate check      # live wrist motion in robot axes (forward = -X, right = +Y, up = +Z)
    $PY -m tracker.calibrate show       # print the saved calibration

Only poses whose interpreted status is POSE are used (raw state 18 is rejected unless
``--diag-accept-state18``; calibration drives nothing, but the saved file is the same either way).
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

from rawfile import create_new
from tracker.calibration import (
    DEFAULT_CONFIG,
    MAX_PIVOT_RMS_M,
    MAX_PIVOT_STD_M,
    CalibrationError,
    TrackerCalibration,
    matrix_to_quat,
    quat_to_matrix,
    rotation_angle_deg,
    solve_pivot,
    yaw_from_captures,
)
from tracker.stats import mean_quaternion
from tracker.vut_client import DEFAULT_SOCKET, TrackerPose, TrackingStatus, VutClient, state_label

STILL_SPREAD_M = 0.01  # a "hold still" window with more spread than this is retaken
RAW_DIR = Path(__file__).resolve().parent.parent / "datasets" / "tracker" / "calib"  # gitignored


def save_raw(raw_dir: Path, step: str, windows: list[list[TrackerPose]]) -> Path | None:
    """Raw poses of each capture window, for later analysis (``window`` index per sample)."""
    rows = [(i, p) for i, w in enumerate(windows) for p in w]
    if not rows:
        return None
    fh, path = create_new(raw_dir / f"{step}_{time.strftime('%Y%m%d_%H%M%S')}.npz")  # never overwrites
    with fh:
        np.savez_compressed(
            fh,
            window=np.array([i for i, _ in rows], dtype=np.int16),
            timestamp_ns=np.array([p.timestamp_ns for _, p in rows], dtype=np.int64),
            recv_ns=np.array([p.recv_ns for _, p in rows], dtype=np.int64),
            position=np.array([p.position for _, p in rows]),
            orientation_xyzw=np.array([p.orientation for _, p in rows]),
            state=np.array([-1 if p.state is None else p.state for _, p in rows], dtype=np.int16),
            tracking=np.array([int(p.tracking) for _, p in rows], dtype=np.int8),
            valid_epoch=np.array([p.valid_epoch for _, p in rows], dtype=np.int32),
        )
    return path


class Session:
    def __init__(self, args: argparse.Namespace) -> None:
        self.cli = VutClient(args.socket, client_name="nero_orca_calibrate", accept_state18=args.diag_accept_state18)
        self._lock = threading.Lock()
        self._buf: list[TrackerPose] = []
        self.cli.add_listener(on_pose=self._on_pose)
        self.serial = args.serial
        self.last_window: list[TrackerPose] = []

    def _on_pose(self, pose: TrackerPose) -> None:
        with self._lock:
            self._buf.append(pose)
            if len(self._buf) > 20000:
                del self._buf[:10000]

    def start(self) -> None:
        self.cli.start()
        if not self.cli.wait_connected(3.0):
            raise SystemExit(f"tracker_server not reachable ({self.cli.last_error}); start VIVE Hub first")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and self.cli.latest(serial=self.serial) is None:
            time.sleep(0.05)
        pose = self.cli.latest(serial=self.serial)
        if pose is None:
            raise SystemExit("no tracker pose (several trackers? pass --serial)")
        self.serial = pose.serial or self.serial
        print(f"tracker {self.serial} (device {pose.device_id}), state {self.status_text(pose.device_id)}")

    def status_text(self, dev: int) -> str:
        return f"{state_label(self.cli.state(dev))}/{self.cli.tracking(dev).name}"

    def capture(self, seconds: float) -> list[TrackerPose]:
        """All poses of the tracker over ``seconds``; raises if fewer than 90% were POSE."""
        with self._lock:
            start = len(self._buf)
        time.sleep(seconds)
        with self._lock:
            window = [p for p in self._buf[start:] if not self.serial or p.serial == self.serial]
        valid = [p for p in window if p.tracking == TrackingStatus.POSE]
        if not window or len(valid) < 0.9 * len(window):
            states = sorted({state_label(p.state) for p in window})
            raise CalibrationError(f"tracking not valid during the capture ({len(valid)}/{len(window)} POSE, states {states})")
        return valid

    def still(self, prompt: str, seconds: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
        """Prompt, wait for Enter, average a still window → (position, rotation matrix)."""
        while True:
            input(f"\n{prompt}\n  준비되면 Enter (움직이지 말고 {seconds:.1f}초 유지) ")
            try:
                poses = self.capture(seconds)
            except CalibrationError as exc:
                print(f"  ✗ {exc}. 다시 합니다.")
                continue
            p = np.array([x.position for x in poses])
            spread = float(np.linalg.norm(p.max(axis=0) - p.min(axis=0)))
            if spread > STILL_SPREAD_M:
                print(f"  ✗ 측정 중 {spread * 100:.1f} cm 움직였습니다 (허용 {STILL_SPREAD_M * 100:.0f} cm). 다시 합니다.")
                continue
            q = mean_quaternion(np.array([x.orientation for x in poses]))
            self.last_window = poses
            print(f"  ✓ {len(poses)} samples, spread {spread * 1000:.1f} mm")
            return p.mean(axis=0), quat_to_matrix(q)

    def stop(self) -> None:
        self.cli.stop()


def _load_or_new(path: Path) -> TrackerCalibration:
    try:
        return TrackerCalibration.load(path)
    except CalibrationError:
        return TrackerCalibration()


YAW_MAX_TURN_DEG = 15.0  # hand turn vs the start capture above which a yaw capture is retaken


def _yaw_report(res, return_err: float, used_wrist: bool) -> str:
    return (f"결과: yaw {math.degrees(res.yaw_rad):+.1f}°  (기준점: {'손목점 (pivot 반영)' if used_wrist else '트래커 원점 (pivot 전)'})\n"
            f"  앞 이동 {res.forward_len_m * 100:.1f} cm (수직 성분 {res.forward_vertical_share * 100:.0f}%), "
            f"오른쪽 이동 {res.right_len_m * 100:.1f} cm (수직 성분 {res.right_vertical_share * 100:.0f}%)\n"
            f"  두 방향 직교 오차 {res.ortho_err_deg:.1f}°, 적합 잔차 {res.residual_deg:.1f}°, 복귀 오차 {return_err * 100:.1f} cm")


def _yaw_quality(res, return_err: float, captures, turns, used_wrist: bool) -> dict:
    def r(v, n=1):  # plain floats for yaml.safe_dump (numpy scalars are refused)
        return round(float(v), n)

    return {
        "forward_cm": r(res.forward_len_m * 100), "right_cm": r(res.right_len_m * 100),
        "forward_vertical_pct": r(res.forward_vertical_share * 100),
        "right_vertical_pct": r(res.right_vertical_share * 100),
        "ortho_err_deg": r(res.ortho_err_deg, 2), "residual_deg": r(res.residual_deg, 2),
        "return_err_cm": r(return_err * 100), "hand_turn_deg": [r(t) for t in turns],
        "reference": "wrist point" if used_wrist else "tracker origin",
        # raw captures (tracker world) so a later pivot can recompute the yaw without redoing it
        "captures": [{"p": [float(v) for v in p], "q_xyzw": [float(v) for v in matrix_to_quat(r)]} for p, r in captures],
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def cmd_yaw(s: Session, args: argparse.Namespace) -> None:
    dist = args.distance_cm
    calib = _load_or_new(args.config)
    used_wrist = bool(np.linalg.norm(calib.t_th) > 0)
    print(f"""
[Yaw 캘리브레이션] 로봇 기준 X/Y 방향을 트래커 맵에 맞춥니다.
- 트래커를 찬 팔의 방향(전완·손 자세)을 측정 내내 바꾸지 마세요. 팔 전체로 평행 이동합니다.
  시작 자세보다 손이 {YAW_MAX_TURN_DEG:.0f}° 넘게 돌아가면 그 단계를 다시 측정합니다.
- '앞'은 로봇 손이 앞으로(로봇이 바라보는 방향, base -X) 가길 원하는 방향,
  '오른쪽'은 로봇 손이 로봇의 오른쪽(base +Y)으로 가길 원하는 방향입니다.
- 이동 거리 약 {dist:.0f} cm (최소 8 cm), 수평으로.
- 기준점: {'손목점 (저장된 pivot 오프셋 사용)' if used_wrist else '트래커 원점 (pivot 미실행: pivot 후 자동 재계산됨)'}""")
    prompts = (
        "1/4 시작 자세: 작업 자세로 손을 몸 앞 가슴 높이에 두고, 손바닥을 아래로 편 채 정지.",
        f"2/4 손을 '앞'으로 {dist:.0f} cm 수평 이동한 뒤 정지.",
        "3/4 시작 위치로 되돌아와 정지.",
        f"4/4 손을 '오른쪽'으로 {dist:.0f} cm 수평 이동한 뒤 정지.",
    )
    captures: list[tuple[np.ndarray, np.ndarray]] = []
    windows: list[list[TrackerPose]] = []
    turns: list[float] = []
    for i, prompt in enumerate(prompts):
        while True:
            p, r = s.still(prompt)
            turn = 0.0 if not captures else rotation_angle_deg(r @ captures[0][1].T)
            if turn <= YAW_MAX_TURN_DEG:
                break
            print(f"  ✗ 손 자세가 시작보다 {turn:.0f}° 돌아갔습니다 (허용 {YAW_MAX_TURN_DEG:.0f}°). "
                  "손등을 시작 때와 같은 방향으로 맞추고 다시 합니다.")
        if i:
            print(f"    손 자세 변화 {turn:.0f}°")
        captures.append((p, r))
        windows.append(s.last_window)
        turns.append(turn)
    res, return_err = yaw_from_captures(captures, calib.t_th)
    print("\n" + _yaw_report(res, return_err, used_wrist))
    calib.serial = s.serial or calib.serial
    calib.yaw_rad = res.yaw_rad
    calib.quality["yaw"] = _yaw_quality(res, return_err, captures, turns, used_wrist)
    print(f"saved -> {calib.save(args.config)}")
    print(f"raw   -> {save_raw(args.raw_dir, 'yaw', windows)}")


def _recompute_yaw_with_wrist(calib: TrackerCalibration) -> None:
    """After a pivot: redo the saved yaw captures with the wrist point."""
    q = calib.quality.get("yaw", {})
    raw = q.get("captures")
    if not raw or len(raw) != 4:
        return
    if q.get("captures_stale"):  # taken with an earlier mount: the new offset does not apply to them
        print("  (저장된 yaw 측정은 이전 장착 기준이라 재계산하지 않습니다. yaw 값은 장착과 무관하므로 그대로 사용합니다.)")
        return
    captures = [(np.array(c["p"]), quat_to_matrix(np.array(c["q_xyzw"]))) for c in raw]
    old = math.degrees(calib.yaw_rad)
    try:
        res, return_err = yaw_from_captures(captures, calib.t_th)
    except CalibrationError as exc:
        print(f"  ! 저장된 yaw 측정을 손목점으로 재계산하지 못했습니다 ({exc}). yaw 단계를 다시 하세요.")
        return
    calib.yaw_rad = res.yaw_rad
    calib.quality["yaw"] = _yaw_quality(res, return_err, captures, q.get("hand_turn_deg", []), True)
    print(f"\n저장된 yaw 측정을 손목점 기준으로 재계산: {old:+.1f}° → {math.degrees(res.yaw_rad):+.1f}°")
    print(_yaw_report(res, return_err, True))


def cmd_pivot(s: Session, args: argparse.Namespace) -> None:
    secs = args.seconds
    print(f"""
[손목 오프셋(pivot) 캘리브레이션] 트래커에서 손목 중심까지의 거리를 구합니다.
- 트래커는 원위 전완(손목 근처 팔뚝)에 찬 상태입니다. 손바닥을 책상에 평평하게 붙여 고정하고,
  손은 움직이지 말고 팔뚝만 손목 중심으로 돌립니다.
- Enter 후 {secs:.0f}초 동안: 팔꿈치를 천천히 들었다 내리기(약 30° 이상) 2회, 팔꿈치를 좌우로 쓸기(±20°) 2회를 반복합니다.
  손바닥이 책상에서 떨어지거나 미끄러지면 다시 합니다.""")
    while True:
        input("\n준비되면 Enter (바로 손목을 움직이기 시작) ")
        try:
            poses = s.capture(secs)
            res = solve_pivot(np.array([p.position for p in poses]),
                              np.array([quat_to_matrix(p.orientation) for p in poses]))
        except CalibrationError as exc:
            print(f"  ✗ {exc}. 다시 합니다.")
            continue
        print(f"raw   -> {save_raw(args.raw_dir, 'pivot', [poses])}")
        rms_ok = res.rms_m <= MAX_PIVOT_RMS_M
        std_ok = res.max_std_m <= MAX_PIVOT_STD_M
        ok = rms_ok and std_ok
        verdict = "✓ 합격" if ok else "✗ 불합격: " + ", ".join(
            ([f"잔차 {MAX_PIVOT_RMS_M * 1000:.0f} mm 초과 (팔뚝이 움직였을 수 있음)"] if not rms_ok else [])
            + ([f"불확실도 {MAX_PIVOT_STD_M * 1000:.0f} mm 초과 (손목을 더 크게 움직이세요)"] if not std_ok else []))
        sd = res.t_std * 1000
        print(f"""
결과: 손목 중심 = 트래커 기준 ({res.t_th[0] * 100:+.1f}, {res.t_th[1] * 100:+.1f}, {res.t_th[2] * 100:+.1f}) cm,
  거리 {np.linalg.norm(res.t_th) * 100:.1f} cm, 잔차 RMS {res.rms_m * 1000:.1f} mm, 회전 범위 {res.rotation_span_deg:.0f}°, {res.samples} samples
  불확실도(1σ) x/y/z {sd[0]:.1f} / {sd[1]:.1f} / {sd[2]:.1f} mm
  {verdict}""")
        if ok or input("  그래도 저장할까요? (yes/no) ").strip().lower() == "yes":
            break
    calib = _load_or_new(args.config)
    calib.serial = s.serial or calib.serial
    calib.t_th = res.t_th
    calib.mount = args.mount or calib.mount
    calib.quality["pivot"] = {"rms_mm": round(res.rms_m * 1000, 2), "span_deg": round(res.rotation_span_deg, 1),
                              "std_mm": [round(float(v) * 1000, 2) for v in res.t_std],
                              "offset_cm": round(float(np.linalg.norm(res.t_th)) * 100, 1),
                              "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _recompute_yaw_with_wrist(calib)
    print(f"saved -> {calib.save(args.config)}")


def cmd_neutral(s: Session, args: argparse.Namespace) -> None:
    calib = TrackerCalibration.load(args.config)
    _, r_wt = s.still("[중립 자세] 손바닥을 아래로 평평하게, 손가락을 '앞'(로봇이 바라보는 방향)으로 향하게 두고 정지.")
    # Neutral hand frame N is defined as aligned with the base axes in this pose: R_BN = I,
    # so R_TN = R_WT^T R_WB = R_WT^T R_BW^T.
    calib.r_tn = r_wt.T @ calib.r_bw.T
    calib.quality["neutral"] = {"when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    print("저장된 중립 자세는 진단용입니다 (상대 회전 추종에는 쓰이지 않음).")
    print(f"saved -> {calib.save(args.config)}")


def cmd_check(s: Session, args: argparse.Namespace) -> None:
    calib = TrackerCalibration.load(args.config)
    print("""
[확인] 손목 위치 변화를 로봇 축으로 표시합니다 (앞 → X 음수, 오른쪽 → Y 양수, 위 → Z 양수).
  시작점은 첫 유효 샘플이고, 추적이 끊겼다 돌아오면(epoch 변경) 다시 0이 됩니다. Ctrl+C로 종료.""")
    origin = None
    origin_rot = None
    epoch = None
    end = None if args.seconds <= 0 else time.monotonic() + args.seconds
    try:
        while end is None or time.monotonic() < end:
            time.sleep(0.5)
            pose = s.cli.latest_valid(serial=s.serial, require="position")
            if pose is None:
                last = s.cli.latest(serial=s.serial)
                st = s.status_text(last.device_id) if last else "no tracker"
                print(f"  [{st}] HOLD (무효) — 복구되면 기준 재설정", flush=True)
                origin = None
                continue
            xyz, rot = calib.wrist_in_base(pose.position, pose.orientation)
            if origin is None or pose.valid_epoch != epoch:
                origin, origin_rot, epoch = xyz, rot, pose.valid_epoch
                print(f"  기준 설정 (epoch {epoch})", flush=True)
            d = (xyz - origin) * 100
            rv = _rotvec_deg(rot @ origin_rot.T)
            print(f"  ΔX {d[0]:+6.1f}  ΔY {d[1]:+6.1f}  ΔZ {d[2]:+6.1f} cm   Δrot(base) "
                  f"({rv[0]:+5.0f} {rv[1]:+5.0f} {rv[2]:+5.0f})°", flush=True)
    except KeyboardInterrupt:
        pass


def _rotvec_deg(r: np.ndarray) -> np.ndarray:
    angle = math.radians(rotation_angle_deg(r))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * math.sin(angle))
    return np.degrees(axis * angle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("yaw", "pivot", "neutral", "check", "show"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--socket", default=DEFAULT_SOCKET)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--distance-cm", type=float, default=20.0, help="yaw: move distance")
    parser.add_argument("--seconds", type=float, default=15.0, help="pivot: capture time; check: run time (0 = until Ctrl+C)")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="where raw capture poses are saved")
    parser.add_argument("--mount", default=None, help='pivot: free-text mount, e.g. "back of right hand"')
    parser.add_argument("--diag-accept-state18", action="store_true",
                        help="diagnostics only: treat raw state 18 as POSE")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.step == "show":
        try:
            calib = TrackerCalibration.load(args.config)
        except CalibrationError as exc:
            sys.exit(str(exc))
        import yaml

        print(f"{args.config}\n{yaml.safe_dump(calib.to_dict(), sort_keys=False)}")
        return
    if args.step in ("neutral", "check") and not args.config.exists():
        sys.exit(f"no tracker calibration at {args.config}; run the yaw step first")
    if args.step == "check" and args.seconds == 15.0:
        args.seconds = 0.0
    s = Session(args)
    s.start()
    try:
        {"yaw": cmd_yaw, "pivot": cmd_pivot, "neutral": cmd_neutral, "check": cmd_check}[args.step](s, args)
    except CalibrationError as exc:
        sys.exit(f"calibration failed: {exc}")
    except (KeyboardInterrupt, EOFError):
        print("\naborted")
    finally:
        s.stop()


if __name__ == "__main__":
    main()
