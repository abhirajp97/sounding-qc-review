"""Per-flight inventory: cadence, gaps, duplicates and channel coverage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .ingest import Flight
from .segments import cadence_s, gap_threshold_s


def audit_flight(f: Flight) -> dict:
    df = f.data
    t = df["time_s"].to_numpy(dtype=float)
    dt = np.diff(t)
    thr = gap_threshold_s(t)
    n = len(df)

    def cov(col: str) -> float:
        return round(float(np.isfinite(df[col]).mean()) * 100, 1) if n else 0.0

    def flag_share(col: str, codes: tuple[float, ...]) -> float:
        q = df[col].to_numpy(dtype=float)
        has = np.isfinite(q)
        return round(float(np.isin(q[has], codes).mean()) * 100, 2) if has.any() else float("nan")

    return {
        "flight_id": f.flight_id,
        "source_file": f.meta.get("source_file"),
        "format": f.meta.get("format"),
        "release_utc": f.meta.get("release_utc"),
        "site": f.meta.get("site"),
        "n_samples": n,
        "duration_s": float(np.nanmax(t) - np.nanmin(t)) if n else 0.0,
        "cadence_s": cadence_s(t),
        "gap_threshold_s": thr,
        "n_gaps": int(np.sum(dt > thr)),
        "max_gap_s": float(np.nanmax(dt)) if len(dt) else 0.0,
        "n_duplicate_times": int(np.sum(dt == 0)),
        "n_time_reversals": int(np.sum(dt < 0)),
        "max_height_m": float(np.nanmax(df["height_m"])) if df["height_m"].notna().any() else float("nan"),
        "min_pressure_hpa": float(np.nanmin(df["pressure_hpa"])) if df["pressure_hpa"].notna().any() else float("nan"),
        "temp_coverage_pct": cov("temp_c"),
        "rh_coverage_pct": cov("rh_pct"),
        "height_coverage_pct": cov("height_m"),
        "pressure_coverage_pct": cov("pressure_hpa"),
        "temp_flag_bad_or_questionable_pct": flag_share("q_t", (2.0, 3.0)),
        "rh_flag_bad_or_questionable_pct": flag_share("q_rh", (2.0, 3.0)),
    }


def inventory(flights: list[Flight]) -> pd.DataFrame:
    return pd.DataFrame([audit_flight(f) for f in flights])


def plot_flight(f: Flight, out: Path) -> Path:
    """Aligned plot: T, RH, height and pressure against time since launch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = f.data
    t = df["time_s"] / 60.0
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    specs = [
        ("temp_c", "Temperature (°C)", "#c0392b"),
        ("rh_pct", "Relative humidity (%)", "#2471a3"),
        ("height_m", "Height (m)", "#555555"),
        ("pressure_hpa", "Pressure (hPa)", "#555555"),
    ]
    for ax, (col, label, color) in zip(axes, specs):
        ax.plot(t, df[col], lw=0.8, color=color)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[3].invert_yaxis()
    axes[-1].set_xlabel("Time since launch (min)")
    fig.suptitle(f"{f.flight_id}  ({f.meta.get('source_file')}, {f.meta.get('release_utc')})")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
