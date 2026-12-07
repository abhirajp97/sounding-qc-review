"""Method C: Isolation Forest challenger.

One model per channel, fitted on per-sample windows from *unmodified*
training flights. Every sample is scored, including samples that trigger
no rule in method B. Runs of high-scoring samples become candidate
intervals labelled ``unclassified``; the evidence lists the measured
features that were most unusual relative to training, so a reviewer sees
*why* the forest found it odd. Interval scores are calibrated to rarity on
training flights per channel and regime (launch / flight), exactly as for B.

Features (per sample, computed within gap-free segments):

    residual     |x - running median| / local robust scale   (as in B)
    variability  local MAD of residuals / precision
    run_length   samples in the surrounding run within one precision step
    jump         |detrended sample-to-sample change| in robust z units
    dz_rate      height change over +-3 samples (m/s)          [context]
    dp_rate      pressure change over +-3 samples (hPa/s)      [context]
    comp_residual / comp_jump  same for the other channel      [context]

``use_context=False`` drops the [context] features (the ablation).

An interval is kept only when its most unusual feature is one of the
channel's own (residual, variability, run_length, jump). Without this gate a
spike in RH also raises a temperature alert through comp_residual, which
spends the review budget twice on one event.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from ..channels import CHANNELS, COMPANION, PRECISION, local_scale, robust_baseline, rolling_mad, run_lengths_within
from ..segments import iter_segments
from .base import CAND_COLUMNS, Candidate, Detector, RarityCalibrator, regime, runs
from .robust import _jump_z

BASE_FEATURES = ["residual", "variability", "run_length", "jump"]
CONTEXT_FEATURES = ["dz_rate", "dp_rate", "comp_residual", "comp_jump"]


def _centered_rate(v: np.ndarray, t: np.ndarray, k: int = 3) -> np.ndarray:
    n = len(v)
    lo = np.clip(np.arange(n) - k, 0, n - 1)
    hi = np.clip(np.arange(n) + k, 0, n - 1)
    dt = t[hi] - t[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(dt > 0, (v[hi] - v[lo]) / dt, 0.0)


def _resid_z(x: np.ndarray, prec: float):
    res = x - robust_baseline(x, 9)
    return np.abs(res) / local_scale(res, prec), res


def segment_features(df: pd.DataFrame, idx: np.ndarray, channel: str) -> pd.DataFrame:
    prec = PRECISION[channel]
    x = df[channel].to_numpy(dtype=float)[idx]
    t = df["time_s"].to_numpy(dtype=float)[idx]
    rz, res = _resid_z(x, prec)
    jz = np.abs(_jump_z(x, prec))
    jump = np.r_[jz, 0.0]
    jump = np.maximum(jump, np.r_[0.0, jz])  # a sample is "jumpy" if either side jumps
    feats = {
        "residual": rz,
        "variability": np.nan_to_num(rolling_mad(res, 21), nan=0.0) / prec,
        "run_length": run_lengths_within(x, prec).astype(float),
        "jump": jump,
    }
    z = df["height_m"].to_numpy(dtype=float)[idx]
    pr = df["pressure_hpa"].to_numpy(dtype=float)[idx]
    feats["dz_rate"] = np.nan_to_num(_centered_rate(z, t))
    feats["dp_rate"] = np.nan_to_num(_centered_rate(pr, t))
    comp = df[COMPANION[channel]].to_numpy(dtype=float)[idx]
    if np.isfinite(comp).all():
        cprec = PRECISION[COMPANION[channel]]
        crz, _ = _resid_z(comp, cprec)
        cjz = np.abs(_jump_z(comp, cprec))
        feats["comp_residual"] = crz
        feats["comp_jump"] = np.maximum(np.r_[cjz, 0.0], np.r_[0.0, cjz])
    else:
        feats["comp_residual"] = np.zeros(len(x))
        feats["comp_jump"] = np.zeros(len(x))
    out = pd.DataFrame(feats)
    out["pos"] = idx
    return out


class IForest(Detector):
    def __init__(self, use_context: bool = True, n_estimators: int = 300, seed: int = 0,
                 candidate_quantile: float = 0.95):
        self.use_context = use_context
        self.n_estimators = n_estimators
        self.seed = seed
        self.candidate_quantile = candidate_quantile
        self.models: dict[str, IsolationForest] = {}
        self.ref: dict[str, dict] = {}
        self.cal = RarityCalibrator()
        self.name = "C_iforest" if use_context else "C_iforest_no_context"

    @property
    def features(self):
        return BASE_FEATURES + (CONTEXT_FEATURES if self.use_context else [])

    def params(self):
        return {"use_context": self.use_context, "features": self.features,
                "n_estimators": self.n_estimators, "seed": self.seed,
                "candidate_quantile": self.candidate_quantile,
                "candidate_threshold": {c: self.ref[c]["threshold"] for c in self.ref},
                "calibration": self.cal.summary()}

    def _features(self, df, channel):
        parts = [segment_features(df, idx, channel).assign(seg=sid)
                 for sid, idx in iter_segments(df, channel, min_len=3)]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=self.features + ["pos"])

    def fit(self, flights):
        for ch in CHANNELS:
            X = pd.concat([self._features(df, ch) for df in flights], ignore_index=True)
            m = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed, n_jobs=1)
            m.fit(X[self.features].to_numpy())
            s = -m.score_samples(X[self.features].to_numpy())
            med = X[self.features].median()
            mad = (X[self.features] - med).abs().median().replace(0, np.nan)
            spread = X[self.features].quantile(0.9) - med
            self.models[ch] = m
            self.ref[ch] = {"threshold": float(np.quantile(s, self.candidate_quantile)),
                            "median": med, "scale": mad.fillna(spread).replace(0, 1.0)}
        # rarity calibration per channel and regime, as for method B
        pooled: dict[tuple, list[float]] = {}
        for df in flights:
            for ch in CHANNELS:
                raw = self._raw_candidates(df, ch)
                for st, sc in zip(raw["start"], raw["score"]):
                    pooled.setdefault((ch, regime(df, st)), []).append(float(sc))
        self.cal.fit(pooled, len(flights))
        return self

    def candidates(self, df, channel):
        raw = self._raw_candidates(df, channel)
        if not self.cal.ref or len(raw) == 0:
            return raw
        out = raw.copy()
        evs, scores = [], []
        for st, sc, ev in zip(raw["start"], raw["score"], raw["evidence"]):
            rg = regime(df, st)
            cal = self.cal((channel, rg), float(sc))
            evs.append(dict(ev, regime=rg, expected_per_flight_at_or_above=float(10 ** -cal)))
            scores.append(cal)
        out["score"] = scores
        out["evidence"] = evs
        return out

    def _raw_candidates(self, df, channel):
        F = self._features(df, channel)
        if F.empty:
            return pd.DataFrame(columns=CAND_COLUMNS)
        m, ref = self.models[channel], self.ref[channel]
        s = -m.score_samples(F[self.features].to_numpy())
        pos = F["pos"].to_numpy()
        rows = []
        # runs must stay inside one gap-free segment: consecutive rows can sit
        # either side of a time gap, so break on segment id, not row position
        seg = F["seg"].to_numpy()
        brk = np.r_[True, (np.diff(pos) != 1) | (np.diff(seg) != 0)]
        hot = s >= ref["threshold"]
        for a, b in runs(hot):
            # split runs at segment breaks
            cuts = [a] + [i for i in range(a + 1, b + 1) if brk[i]] + [b + 1]
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                k = lo + int(np.argmax(s[lo:hi]))
                dev = ((F.loc[k, self.features] - ref["median"][self.features]) / ref["scale"][self.features])
                top = dev.abs().sort_values(ascending=False).head(3)
                # Channel attribution: the strongest evidence must come from this
                # channel's own features. Otherwise the same anomaly would raise
                # an alert on both channels (the other channel reports it).
                if top.index[0] not in BASE_FEATURES:
                    continue
                ev = {f: {"value": float(F.loc[k, f]), "dev": float(dev[f])} for f in top.index}
                rows.append(Candidate(
                    int(pos[lo]), int(pos[hi - 1]), float(s[k]), "unclassified",
                    "isolation score {:.3f}; most unusual: {}".format(
                        s[k], ", ".join(f"{f}={F.loc[k, f]:.2f}" for f in top.index)),
                    {"isolation_score": float(s[k]), "top_features": ev},
                ).__dict__)
        if not rows:
            return pd.DataFrame(columns=CAND_COLUMNS)
        return pd.DataFrame(rows).sort_values(["start", "end"]).reset_index(drop=True)
