"""Split a flight into contiguous segments at time gaps.

Every detector works segment by segment, so no window, neighbour set or
merged interval can straddle a gap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cadence_s(time_s: np.ndarray) -> float:
    dt = np.diff(time_s[np.isfinite(time_s)])
    dt = dt[dt > 0]
    return float(np.median(dt)) if len(dt) else float("nan")


def gap_threshold_s(time_s: np.ndarray, factor: float = 5.0, min_gap_s: float = 10.0) -> float:
    c = cadence_s(time_s)
    return max(min_gap_s, factor * c) if np.isfinite(c) else min_gap_s


def segment_ids(df: pd.DataFrame, channel: str | None = None, factor: float = 5.0,
                min_gap_s: float = 10.0) -> np.ndarray:
    """Return a segment id per row (-1 for rows unusable on ``channel``).

    A new segment starts when the time step exceeds the gap threshold, when
    time goes backwards/duplicates, or after a run of missing ``channel``
    values longer than the gap threshold.
    """
    t = df["time_s"].to_numpy(dtype=float)
    valid = np.isfinite(t)
    if channel is not None:
        valid &= np.isfinite(df[channel].to_numpy(dtype=float))
    thr = gap_threshold_s(t, factor, min_gap_s)

    seg = np.full(len(df), -1, dtype=np.int64)
    current, last_t = -1, None
    for i in np.flatnonzero(valid):
        if last_t is None or (t[i] - last_t) > thr or t[i] <= last_t:
            current += 1
        seg[i] = current
        last_t = t[i]
    return seg


def iter_segments(df: pd.DataFrame, channel: str, min_len: int = 1, **kw):
    """Yield (segment_id, positional indices) for each segment on ``channel``."""
    seg = segment_ids(df, channel, **kw)
    for s in np.unique(seg[seg >= 0]):
        idx = np.flatnonzero(seg == s)
        if len(idx) >= min_len:
            yield int(s), idx
