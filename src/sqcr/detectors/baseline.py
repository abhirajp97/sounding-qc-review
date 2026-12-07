"""Method A: fixed per-channel thresholds.

* Rate: flag a sample whose change from the previous sample exceeds a fixed
  rate (units per second).
* Repeat: flag runs of identical values lasting longer than a fixed time.

Scores are the measured rate (or duration) divided by the fixed threshold,
so a score of 1 means "exactly at the threshold". This is deliberately
simple: added complexity has to beat it.
"""

from __future__ import annotations

import numpy as np

from .base import Candidate, Detector, runs

RATE_PER_S = {"temp_c": 0.10, "rh_pct": 1.0}  # 1 °C or 10 %RH per 10 s sample
REPEAT_S = {"temp_c": 60.0, "rh_pct": 60.0}
MIN_SCORE = 0.3  # candidates below this are never alerts at any sensible budget


class Baseline(Detector):
    name = "A_baseline"

    def __init__(self, rate_per_s=None, repeat_s=None):
        self.rate_per_s = dict(rate_per_s or RATE_PER_S)
        self.repeat_s = dict(repeat_s or REPEAT_S)

    def params(self):
        return {"rate_per_s": self.rate_per_s, "repeat_s": self.repeat_s}

    def to_dict(self) -> dict:
        return {"method": self.name, "params": self.params()}

    @classmethod
    def from_dict(cls, d: dict) -> "Baseline":
        return cls(**d["params"])

    def _segment(self, df, idx, channel):
        x = df[channel].to_numpy(dtype=float)[idx]
        t = df["time_s"].to_numpy(dtype=float)[idx]
        dt = np.diff(t)
        rate = np.abs(np.diff(x)) / np.where(dt > 0, dt, np.nan)
        thr = self.rate_per_s[channel]
        for j in np.flatnonzero(rate / thr >= MIN_SCORE):
            pos = int(idx[j + 1])
            yield Candidate(
                pos, pos, float(rate[j] / thr), "spike",
                f"change {x[j + 1] - x[j]:+.1f} in {dt[j]:.0f} s exceeds fixed rate",
                {"delta": float(x[j + 1] - x[j]), "rate_per_s": float(rate[j]), "threshold": thr},
            )
        same = np.concatenate([[False], np.diff(x) == 0])
        # a run of k equal steps covers k+1 samples
        for s, e in runs(same):
            s0 = s - 1
            dur = t[e] - t[s0]
            sc = dur / self.repeat_s[channel]
            if sc >= MIN_SCORE:
                yield Candidate(
                    int(idx[s0]), int(idx[e]), float(sc), "stuck",
                    f"value {x[s0]:.1f} repeated for {dur:.0f} s",
                    {"value": float(x[s0]), "duration_s": float(dur), "threshold_s": self.repeat_s[channel]},
                )
