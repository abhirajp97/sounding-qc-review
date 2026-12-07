"""Deterministic, labelled fault injection into copies of real flights.

Three fault types, each on a single channel:

* ``spike``  - 1-2 samples displaced, then the signal returns.
* ``stuck``  - the reading freezes at its current value for several samples
               while the balloon keeps moving.
* ``offset`` - the signal is displaced by a constant for several samples,
               then returns (temporary level shift).

Sign, magnitude, duration and position are drawn from a generator seeded
by (global seed, flight id, copy number), so the same inputs always give
the same flights and labels. Severity is expressed as contrast against the
local background variability, so "subtle" means subtle for *that* stretch
of that flight: contrast = |displacement| / local sample-to-sample
variability (MAD of first differences, floored at reporting precision).
For stuck readings the "displacement" is the true change the freeze hid.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .channels import CHANNELS, PRECISION, diff_scale
from .segments import iter_segments

FAULT_TYPES = ("spike", "stuck", "offset")

DEFAULT_CFG = {
    "events_per_channel": 2,
    "margin": 12,  # samples kept clear between events and from segment edges
    "spike_magnitude": {"temp_c": [0.15, 3.0], "rh_pct": [0.5, 20.0]},
    "spike_len_probs": [0.8, 0.2],  # P(1 sample), P(2 samples)
    "offset_magnitude": {"temp_c": [0.15, 2.5], "rh_pct": [1.0, 15.0]},
    "offset_len": [3, 18],
    "stuck_len": [3, 24],
    "severity_bins": [3.0, 8.0],  # contrast < 3 subtle, < 8 moderate, else obvious
}


@dataclass
class InjectedEvent:
    event_uid: str
    flight_id: str  # id of the modified copy
    source_flight_id: str
    copy: int
    channel: str
    fault_type: str
    start: int  # orig_idx, inclusive
    end: int  # orig_idx, inclusive
    duration_samples: int
    duration_s: float
    magnitude: float  # signed displacement; for stuck, the true change hidden by the freeze
    background_noise: float
    contrast: float
    severity: str


def stable_int(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:15], 16)


def severity_bin(contrast: float, bins=DEFAULT_CFG["severity_bins"]) -> str:
    if contrast < bins[0]:
        return "subtle"
    if contrast < bins[1]:
        return "moderate"
    return "obvious"


def _log_uniform(rng, lo, hi) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def copy_id(flight_id: str, copy: int) -> str:
    return f"{flight_id}~c{copy}"


def inject_flight(df: pd.DataFrame, copy: int, seed: int, cfg: dict | None = None):
    """Return (modified copy, list[InjectedEvent]). ``df`` is never modified."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    src_id = str(df["flight_id"].iat[0])
    rng = np.random.default_rng([seed, stable_int(src_id), copy])
    out = df.copy()
    cid = copy_id(src_id, copy)
    out["flight_id"] = cid
    t = df["time_s"].to_numpy(dtype=float)
    events: list[InjectedEvent] = []
    margin = cfg["margin"]

    for channel in CHANNELS:
        x0 = df[channel].to_numpy(dtype=float)
        x = out[channel].to_numpy(dtype=float).copy()
        segs = [idx for _, idx in iter_segments(df, channel, min_len=4 * margin)]
        if not segs:
            continue
        scale = np.full(len(df), np.nan)
        for idx in segs:
            scale[idx] = diff_scale(x0[idx], PRECISION[channel])
        taken: list[tuple[int, int]] = []

        for k in range(cfg["events_per_channel"]):
            ftype = FAULT_TYPES[int(rng.integers(len(FAULT_TYPES)))]
            if ftype == "spike":
                length = 1 + int(rng.choice(2, p=cfg["spike_len_probs"]))
            elif ftype == "offset":
                length = int(rng.integers(cfg["offset_len"][0], cfg["offset_len"][1] + 1))
            else:
                length = int(rng.integers(cfg["stuck_len"][0], cfg["stuck_len"][1] + 1))

            placed = None
            for _ in range(100):
                idx = segs[int(rng.integers(len(segs)))]
                lo, hi = margin, len(idx) - margin - length
                if hi <= lo:
                    continue
                s_local = int(rng.integers(lo, hi))
                s, e = int(idx[s_local]), int(idx[s_local + length - 1])
                if all(e + margin < a or s - margin > b for a, b in taken):
                    placed = (s, e)
                    break
            if placed is None:
                continue
            s, e = placed
            taken.append(placed)
            noise = float(np.nanmedian(scale[max(0, s - 15) : e + 16]))
            sign = 1.0 if rng.random() < 0.5 else -1.0

            if ftype in ("spike", "offset"):
                lo_m, hi_m = cfg[f"{ftype}_magnitude"][channel]
                mag = sign * _log_uniform(rng, lo_m, hi_m)
                newvals = x[s : e + 1] + mag
                if channel == "rh_pct":
                    newvals = np.clip(newvals, 0.0, 100.0)
                newvals = np.round(newvals, 1)  # keep reporting precision
                applied = float(np.median(newvals - x[s : e + 1]))
                x[s : e + 1] = newvals
                contrast = abs(applied) / noise
                magnitude = applied
            else:  # stuck: freeze at the value just before the event
                hold = x[s - 1]
                true = x0[s : e + 1]
                x[s : e + 1] = hold
                magnitude = float(np.nanmax(true) - np.nanmin(np.append(true, hold)))
                contrast = abs(magnitude) / noise

            events.append(
                InjectedEvent(
                    event_uid=f"{cid}~{channel}~{k}",
                    flight_id=cid,
                    source_flight_id=src_id,
                    copy=copy,
                    channel=channel,
                    fault_type=ftype,
                    start=int(df["orig_idx"].iat[s]),
                    end=int(df["orig_idx"].iat[e]),
                    duration_samples=e - s + 1,
                    duration_s=float(t[e] - t[s]) if e > s else 0.0,
                    magnitude=round(magnitude, 3),
                    background_noise=round(noise, 4),
                    contrast=round(contrast, 3),
                    severity=severity_bin(contrast, cfg["severity_bins"]),
                )
            )
        out[channel] = x
    return out, events


def build_copies(flights: list[pd.DataFrame], n_copies: int, seed: int, cfg: dict | None = None):
    copies, labels = [], []
    for df in flights:
        for c in range(n_copies):
            mod, ev = inject_flight(df, c, seed, cfg)
            copies.append(mod)
            labels.extend(asdict(e) for e in ev)
    return copies, pd.DataFrame(labels)
