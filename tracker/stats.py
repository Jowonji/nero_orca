"""Rate, latency and static-jitter statistics over a recorded stream of tracker poses.

``summarize`` takes plain arrays (as stored by ``tracker/listen.py --out``) so the same numbers
come out of a live run and of a saved log:

- rate: from the server timestamps (what the tracker delivered) and from receive times
- gaps: inter-arrival intervals; ``gaps_over_ms`` counts dropouts longer than a threshold
- latency: ``recv_ns - timestamp_ns`` (both CLOCK_MONOTONIC on the same host)
- jitter: spread around the window mean while the tracker is held still: position std per axis
  and its RMS radius (mm), orientation angle from the mean quaternion (deg), and drift as the
  difference between the first and last ``drift_window_s`` means
"""

from __future__ import annotations

import math

import numpy as np


def _pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if x.size else float("nan")


def mean_quaternion(quats: np.ndarray) -> np.ndarray:
    """Sign-aligned normalised mean (fine for the small spreads of a static tracker)."""
    q = np.asarray(quats, dtype=np.float64).reshape(-1, 4)
    ref = q[0]
    aligned = np.where((q @ ref)[:, None] < 0.0, -q, q)
    m = aligned.mean(axis=0)
    return m / np.linalg.norm(m)


def angles_from_deg(quats: np.ndarray, ref: np.ndarray) -> np.ndarray:
    d = np.clip(np.abs(np.asarray(quats, dtype=np.float64).reshape(-1, 4) @ ref), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(d))


def summarize(
    timestamp_ns: np.ndarray,
    recv_ns: np.ndarray,
    position: np.ndarray | None = None,
    orientation: np.ndarray | None = None,
    gap_threshold_ms: float = 50.0,
    drift_window_s: float = 1.0,
) -> dict[str, float]:
    ts = np.asarray(timestamp_ns, dtype=np.int64)
    rx = np.asarray(recv_ns, dtype=np.int64)
    n = int(ts.size)
    out: dict[str, float] = {"count": float(n)}
    if n < 2:
        return out
    duration = (ts[-1] - ts[0]) * 1e-9
    out["duration_s"] = duration
    out["rate_hz"] = (n - 1) / duration if duration > 0 else float("nan")
    rx_span = (rx[-1] - rx[0]) * 1e-9
    out["recv_rate_hz"] = (n - 1) / rx_span if rx_span > 0 else float("nan")

    gaps_ms = np.diff(ts) * 1e-6
    out["gap_mean_ms"] = float(gaps_ms.mean())
    out["gap_p95_ms"] = _pct(gaps_ms, 95)
    out["gap_max_ms"] = float(gaps_ms.max())
    out["gaps_over_ms"] = float(np.count_nonzero(gaps_ms > gap_threshold_ms))
    out["non_monotonic"] = float(np.count_nonzero(gaps_ms <= 0.0))
    rx_gaps_ms = np.diff(rx) * 1e-6
    out["recv_gap_p95_ms"] = _pct(rx_gaps_ms, 95)
    out["recv_gap_max_ms"] = float(rx_gaps_ms.max())

    lat_ms = (rx - ts) * 1e-6
    out["latency_mean_ms"] = float(lat_ms.mean())
    out["latency_p50_ms"] = _pct(lat_ms, 50)
    out["latency_p95_ms"] = _pct(lat_ms, 95)
    out["latency_max_ms"] = float(lat_ms.max())
    out["latency_min_ms"] = float(lat_ms.min())

    t = (ts - ts[0]) * 1e-9
    early = t <= drift_window_s
    late = t >= t[-1] - drift_window_s
    if position is not None:
        p = np.asarray(position, dtype=np.float64).reshape(-1, 3)
        dev = p - p.mean(axis=0)
        std = dev.std(axis=0) * 1e3
        out["pos_std_x_mm"], out["pos_std_y_mm"], out["pos_std_z_mm"] = (float(v) for v in std)
        radius = np.linalg.norm(dev, axis=1) * 1e3
        out["pos_rms_mm"] = float(math.sqrt(float(np.mean(radius**2))))
        out["pos_max_dev_mm"] = float(radius.max())
        out["pos_drift_mm"] = float(np.linalg.norm(p[late].mean(axis=0) - p[early].mean(axis=0)) * 1e3)
    if orientation is not None:
        q = np.asarray(orientation, dtype=np.float64).reshape(-1, 4)
        ang = angles_from_deg(q, mean_quaternion(q))
        out["rot_rms_deg"] = float(math.sqrt(float(np.mean(ang**2))))
        out["rot_max_dev_deg"] = float(ang.max())
        q_early, q_late = mean_quaternion(q[early]), mean_quaternion(q[late])
        out["rot_drift_deg"] = float(angles_from_deg(q_late[None], q_early)[0])
    return out


def format_summary(stats: dict[str, float]) -> str:
    def g(key: str, fmt: str = "{:.2f}") -> str:
        v = stats.get(key)
        return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v)

    lines = [
        f"samples {g('count', '{:.0f}')} over {g('duration_s')} s",
        f"rate {g('rate_hz', '{:.1f}')} Hz (server ts), {g('recv_rate_hz', '{:.1f}')} Hz (receive)",
        f"gap mean {g('gap_mean_ms')} / p95 {g('gap_p95_ms')} / max {g('gap_max_ms')} ms, "
        f">threshold {g('gaps_over_ms', '{:.0f}')}, non-monotonic {g('non_monotonic', '{:.0f}')}",
        f"latency mean {g('latency_mean_ms')} / p50 {g('latency_p50_ms')} / p95 {g('latency_p95_ms')}"
        f" / max {g('latency_max_ms')} ms (min {g('latency_min_ms')})",
    ]
    if "pos_rms_mm" in stats:
        lines.append(
            f"position std x/y/z {g('pos_std_x_mm')}/{g('pos_std_y_mm')}/{g('pos_std_z_mm')} mm, "
            f"rms {g('pos_rms_mm')} mm, max dev {g('pos_max_dev_mm')} mm, drift {g('pos_drift_mm')} mm"
        )
    if "rot_rms_deg" in stats:
        lines.append(
            f"orientation rms {g('rot_rms_deg', '{:.3f}')} deg, max dev {g('rot_max_dev_deg', '{:.3f}')}"
            f" deg, drift {g('rot_drift_deg', '{:.3f}')} deg"
        )
    return "\n".join(lines)
