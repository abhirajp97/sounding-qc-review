"""Label each sample as ascent, descent or level flight.

Conventional radiosondes only ascend, but long-duration balloons (e.g.
WindBorne) also descend and hold altitude. A reading that barely changes
means something different in level flight than in a fast climb, so every
event carries the flight phase it occurred in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ASCENT, DESCENT, LEVEL, UNKNOWN = "ascent", "descent", "level", "unknown"


def vertical_speed(df: pd.DataFrame, window_s: float = 60.0) -> np.ndarray:
    """Smoothed dz/dt in m/s (centred difference over ``window_s``)."""
    t = df["time_s"].to_numpy(dtype=float)
    z = df["height_m"].to_numpy(dtype=float)
    out = np.full(len(df), np.nan)
    ok = np.isfinite(t) & np.isfinite(z)
    if ok.sum() < 2:
        return out
    tt, zz = t[ok], z[ok]
    half = window_s / 2.0
    lo = np.searchsorted(tt, tt - half, side="left")
    hi = np.searchsorted(tt, tt + half, side="right") - 1
    dt = tt[hi] - tt[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(dt > 0, (zz[hi] - zz[lo]) / dt, np.nan)
    out[ok] = w
    return out


def label_phases(df: pd.DataFrame, level_ms: float = 1.0, window_s: float = 60.0) -> np.ndarray:
    w = vertical_speed(df, window_s)
    lab = np.full(len(df), UNKNOWN, dtype=object)
    lab[w > level_ms] = ASCENT
    lab[w < -level_ms] = DESCENT
    lab[np.abs(w) <= level_ms] = LEVEL
    return lab


def dominant_phase(labels: np.ndarray, start: int, end: int) -> str:
    seg = labels[start : end + 1]
    if len(seg) == 0:
        return UNKNOWN
    vals, counts = np.unique(seg, return_counts=True)
    return str(vals[np.argmax(counts)])
