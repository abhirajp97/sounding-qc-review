"""Channel definitions and shared robust signal helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

CHANNELS = ("temp_c", "rh_pct")
COMPANION = {"temp_c": "rh_pct", "rh_pct": "temp_c"}
# Reporting precision (ESC: one decimal place). Used as a floor for scales.
PRECISION = {"temp_c": 0.1, "rh_pct": 0.1}
UNITS = {"temp_c": "°C", "rh_pct": "%"}
LABEL = {"temp_c": "Temperature", "rh_pct": "Relative humidity"}
MAD_K = 1.4826


def rolling_median(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, center=True, min_periods=1).median().to_numpy()


def rolling_mad(x: np.ndarray, w: int) -> np.ndarray:
    s = pd.Series(x)
    med = s.rolling(w, center=True, min_periods=3).median()
    # MAD around the rolling median of each window, approximated with a
    # rolling median of absolute deviations (fast and robust enough here).
    return (s - med).abs().rolling(w, center=True, min_periods=3).median().to_numpy()


def detrend(x: np.ndarray, w: int = 9) -> np.ndarray:
    """Residual from a centred running median (resists excursions up to w//2 samples)."""
    return x - rolling_median(x, w)


def local_scale(res: np.ndarray, precision: float, w: int = 21) -> np.ndarray:
    s = MAD_K * rolling_mad(res, w)
    s = np.where(np.isfinite(s), s, precision)
    return np.maximum(s, precision)


def run_lengths_within(x: np.ndarray, tol: float) -> np.ndarray:
    """For each sample, length of the maximal run containing it whose range stays <= tol."""
    n = len(x)
    out = np.ones(n, dtype=np.int64)
    i = 0
    while i < n:
        lo = hi = x[i]
        j = i + 1
        while j < n:
            lo2, hi2 = min(lo, x[j]), max(hi, x[j])
            if hi2 - lo2 > tol + 1e-9:
                break
            lo, hi = lo2, hi2
            j += 1
        out[i:j] = np.maximum(out[i:j], j - i)
        i = j if j - i > 1 else i + 1
    return out


def diff_scale(x: np.ndarray, prec: float, w: int = 21) -> np.ndarray:
    """Per-sample robust scale of local sample-to-sample variability.

    MAD of first differences in a centred window, floored at the reporting
    precision. A spike or stuck run has to stand out against how much this
    stretch of the flight normally moves between samples; a residual-based
    MAD collapses on smooth stretches and over-scores ordinary RH steps.
    """
    if len(x) < 2:
        return np.full(len(x), prec)
    s = MAD_K * rolling_mad(np.diff(x), w)
    s = np.r_[s[:1], s]  # align differences to samples
    return np.maximum(np.nan_to_num(s, nan=prec), prec)


def robust_baseline(x: np.ndarray, w: int = 9) -> np.ndarray:
    """Centred running median, with a robust line at the ends.

    A centred median window is clipped at the start and end of a segment, so
    on a steady trend (e.g. -6.5 K/km while climbing) it lags and the first
    and last few samples look displaced. Within half a window of either end
    the baseline is instead a Theil-Sen line fitted to the first/last ``w``
    samples, which follows the trend and still ignores one or two outliers.
    """
    from scipy.stats import theilslopes

    n = len(x)
    base = np.array(rolling_median(x, w), dtype=float)  # writable copy
    h = w // 2
    if n < w or h == 0:
        return base
    i = np.arange(n, dtype=float)
    for sl, edge in ((slice(0, w), slice(0, h)), (slice(n - w, n), slice(n - h, n))):
        xi, yi = i[sl], x[sl]
        ok = np.isfinite(yi)
        if ok.sum() >= 3:
            slope, icept, _, _ = theilslopes(yi[ok], xi[ok])
            base[edge] = icept + slope * i[edge]
    return base
