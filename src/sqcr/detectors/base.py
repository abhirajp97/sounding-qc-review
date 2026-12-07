"""Common detector interface.

Every detector turns one flight + one channel into *candidate intervals*:
rows of (start, end, score, kind, reason, evidence) where start/end are
inclusive row positions. Higher score = more suspicious. Candidates are
generated segment by segment, so none spans a gap. A shared score
threshold, chosen on validation flights to meet the review budget, turns
candidates into alerts (see ``sqcr.intervals``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..segments import iter_segments

CAND_COLUMNS = ["start", "end", "score", "kind", "reason", "evidence"]


@dataclass
class Candidate:
    start: int
    end: int
    score: float
    kind: str
    reason: str
    evidence: dict = field(default_factory=dict)


class Detector:
    name = "base"

    def params(self) -> dict:
        return {}

    def fit(self, flights: list[pd.DataFrame]) -> "Detector":
        return self

    def candidates(self, df: pd.DataFrame, channel: str) -> pd.DataFrame:
        rows: list[Candidate] = []
        for _, idx in iter_segments(df, channel, min_len=3):
            for c in self._segment(df, idx, channel):
                rows.append(c)
        if not rows:
            return pd.DataFrame(columns=CAND_COLUMNS)
        out = pd.DataFrame([c.__dict__ for c in rows])
        out = out[np.isfinite(out["score"])]
        return out.sort_values(["start", "end"]).reset_index(drop=True)

    def _segment(self, df: pd.DataFrame, idx: np.ndarray, channel: str):
        raise NotImplementedError


def runs(mask: np.ndarray):
    """Yield (start, end) inclusive local positions of True runs."""
    if not mask.any():
        return
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1):
        yield int(s), int(e)


LAUNCH_WINDOW_S = 60.0


def regime(df: pd.DataFrame, start: int, launch_window_s: float = LAUNCH_WINDOW_S) -> str:
    """``launch`` for the first minute after release (sensor still settling), else ``flight``."""
    t0 = df["time_s"].iat[int(start)]
    return "launch" if np.isfinite(t0) and t0 < launch_window_s else "flight"


class RarityCalibrator:
    """Map raw scores to ``-log10(expected candidates per flight scoring >= s)``.

    Fitted on unmodified training flights, separately per key (e.g. channel,
    test and regime). Scores beyond anything seen in training extrapolate
    gently so their order is kept.
    """

    def __init__(self):
        self.ref: dict[tuple, np.ndarray] = {}
        self.n_flights = 0

    def fit(self, pooled: dict[tuple, list[float]], n_flights: int) -> "RarityCalibrator":
        self.ref = {k: np.sort(np.asarray(v, dtype=float)) for k, v in pooled.items()}
        self.n_flights = n_flights
        return self

    def __call__(self, key: tuple, raw: float) -> float:
        n = max(self.n_flights, 1)
        ref = self.ref.get(key)
        if ref is None or len(ref) == 0:  # never seen in training: rarer than 1 per 2n flights, keep raw order
            return float(np.log10(2 * n) + np.log10(1.0 + max(raw, 0.0)))
        count_ge = len(ref) - np.searchsorted(ref, raw, side="left")
        if count_ge == 0:
            return float(-np.log10(0.5 / n) + np.log10(max(raw, 1e-9) / max(ref[-1], 1e-9)))
        return float(-np.log10(count_ge / n))

    def to_dict(self) -> dict:
        return {"flights": self.n_flights,
                "ref": {"|".join(map(str, k)): [round(float(x), 6) for x in v] for k, v in sorted(self.ref.items())}}

    @classmethod
    def from_dict(cls, d: dict) -> "RarityCalibrator":
        c = cls()
        c.n_flights = int(d["flights"])
        c.ref = {tuple(k.split("|")): np.asarray(v, dtype=float) for k, v in d["ref"].items()}
        return c

    def summary(self) -> dict:
        return {"flights": self.n_flights, "candidates": {"/".join(map(str, k)): int(len(v)) for k, v in sorted(self.ref.items())}}
