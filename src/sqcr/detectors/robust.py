"""Method B: robust statistical detector.

Spikes
    Compare each sample with the running median of its neighbours (9 samples,
    so excursions of up to 4 samples cannot drag the median), and scale the
    difference by the median absolute deviation of nearby sample-to-sample
    changes, floored at the reporting precision.

Stuck readings
    Find runs whose values stay within one precision step, and ask how much
    the reading *should* have changed given the altitude traversed and the
    local vertical gradient around the run. Holding still while climbing
    500 m through a normal lapse rate is suspicious; holding still while
    level, or inside an isothermal layer, is not.

Temporary level shifts
    Pair an abrupt jump with an opposite jump 3-30 samples later. Fit a line
    through the samples before and after, measure the median displacement
    during, and check whether the signal returns to the line afterwards.
    Shifts that do not return, or that coincide with an abrupt change in the
    other channel (e.g. a cloud boundary), are labelled ``review``: a real
    atmospheric layer is plausible.
"""

from __future__ import annotations

import numpy as np

from ..channels import COMPANION, MAD_K, PRECISION, diff_scale, robust_baseline, rolling_mad, rolling_median
from .base import Candidate, Detector, RarityCalibrator, regime, runs

DEFAULTS = {
    "spike_window": 9,
    "scale_window": 21,
    "spike_min_z": 2.5,
    "stuck_min_len": 3,
    "stuck_gradient_window": 30,
    "stuck_time_scale_s": 600.0,
    "shift_min_len": 3,
    "shift_max_len": 30,
    "shift_context": 8,
    "jump_min_z": 2.5,
    "companion_jump_z": 3.0,
    "launch_window_s": 60.0,
}


def _value_runs(x: np.ndarray, tol: float, min_len: int):
    """Maximal runs whose range stays within tol (greedy left-to-right)."""
    n, i = len(x), 0
    while i < n:
        lo = hi = x[i]
        j = i + 1
        while j < n and max(hi, x[j]) - min(lo, x[j]) <= tol + 1e-9:
            lo, hi = min(lo, x[j]), max(hi, x[j])
            j += 1
        if j - i >= min_len:
            yield i, j - 1
        i = j


def _jump_z(x: np.ndarray, prec: float) -> np.ndarray:
    """Detrended sample-to-sample jumps in robust z units (index k = jump k->k+1)."""
    dx = np.diff(x)
    j = dx - rolling_median(dx, 15)
    sc = np.maximum(np.nan_to_num(MAD_K * rolling_mad(j, 31), nan=prec), prec)
    return j / sc


class Robust(Detector):
    """Robust rules, ranked by how rare each rule's score is on unmodified flights.

    The spike, stuck and shift tests produce scores in different units. After
    ``fit`` on training flights, each raw score is replaced by
    ``-log10(expected candidates per flight scoring at least this high)`` for
    that channel, test and regime, so one threshold spends the review budget
    on the most surprising evidence whichever test produced it. The raw score
    stays in the evidence.

    Regime is ``launch`` for the first 60 s after release (the sensor is still
    settling, and large transients are common) and ``flight`` otherwise, so a
    mid-flight spike is judged against mid-flight behaviour.
    """

    name = "B_robust"

    def __init__(self, precision: dict | None = None, **kw):
        self.p = {**DEFAULTS, **kw}
        self.cal = RarityCalibrator()
        # Instrument reporting step per channel. Defaults to the ESC precision
        # (0.1); override for instruments that report more coarsely, e.g.
        # WindBorne temperature in ~0.27 °C steps. Instrument metadata, not tuning.
        self.precision: dict[str, float] = dict(precision or {})

    def params(self):
        return {**self.p, "calibration": self.cal.summary()}

    def to_dict(self) -> dict:
        return {"method": self.name, "params": dict(self.p), "calibration": self.cal.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> "Robust":
        r = cls(**d["params"])
        r.cal = RarityCalibrator.from_dict(d["calibration"])
        return r

    def fit(self, flights):
        from ..channels import CHANNELS

        pooled: dict[tuple, list[float]] = {}
        for df in flights:
            for ch in CHANNELS:
                raw = super().candidates(df, ch)
                for st, sc, ev in zip(raw["start"], raw["score"], raw["evidence"]):
                    key = (ch, ev["test"], regime(df, st, self.p["launch_window_s"]))
                    pooled.setdefault(key, []).append(float(sc))
        self.cal.fit(pooled, len(flights))
        return self

    def candidates(self, df, channel):
        raw = super().candidates(df, channel)
        if not self.cal.ref or len(raw) == 0:
            return raw
        out = raw.copy()
        evs, scores = [], []
        for st, sc, ev in zip(raw["start"], raw["score"], raw["evidence"]):
            rg = regime(df, st, self.p["launch_window_s"])
            cal = self.cal((channel, ev["test"], rg), float(sc))
            evs.append(dict(ev, raw_score=float(sc), regime=rg,
                            expected_per_flight_at_or_above=float(10 ** -cal)))
            scores.append(cal)
        out["score"] = scores
        out["evidence"] = evs
        return out

    def _segment(self, df, idx, channel):
        p, prec = self.p, self.precision.get(channel, PRECISION[channel])
        x = df[channel].to_numpy(dtype=float)[idx]
        t = df["time_s"].to_numpy(dtype=float)[idx]
        z = df["height_m"].to_numpy(dtype=float)[idx]
        comp = df[COMPANION[channel]].to_numpy(dtype=float)[idx]
        yield from self._spikes(x, idx, prec)
        yield from self._stuck(x, t, z, idx, prec, bounded=(channel == "rh_pct"))
        yield from self._shifts(x, t, comp, idx, prec, COMPANION[channel])

    # ---------------------------------------------------------------- spikes
    def _spikes(self, x, idx, prec):
        p = self.p
        med = robust_baseline(x, p["spike_window"])
        res = x - med
        scale = diff_scale(x, prec, p["scale_window"])
        zz = np.abs(res) / scale
        n = len(x)
        for s, e in runs(zz >= p["spike_min_z"]):
            k = s + int(np.argmax(zz[s : e + 1]))
            kind = "spike" if e - s + 1 <= 2 else "excursion"
            note, returns, after_dev = "", None, None
            # Does the signal come back to the trend it was on before? A sample
            # that leaves and returns is fault-like; a jump that carries on from
            # a new level (e.g. a cloud-top inversion) is layer-like.
            b0, a1 = max(0, s - 5), min(n, e + 4)
            if s - b0 >= 3 and a1 - (e + 1) >= 2:
                tb = np.arange(b0, s)
                coef = np.polyfit(tb, x[b0:s], 1)
                peak_dev = float(x[k] - np.polyval(coef, k))
                after_dev = float(np.median(x[e + 1 : a1] - np.polyval(coef, np.arange(e + 1, a1))))
                returns = abs(after_dev) < max(0.5 * abs(peak_dev), 2 * prec)
                if not returns:
                    kind = "review"
                    note = f"; does not return to the earlier trend (stays {after_dev:+.1f} off: step or layer?)"
            elif s - b0 < 3:
                note = "; at the start of the record, so no earlier trend to compare"
            yield Candidate(
                int(idx[s]), int(idx[e]), float(zz[k]), kind,
                f"{x[k]:.1f} vs neighbour median {med[k]:.1f}: {zz[k]:.1f} robust SDs" + note,
                {"value": float(x[k]), "neighbour_median": float(med[k]),
                 "residual": float(res[k]), "scale": float(scale[k]), "n_samples": e - s + 1,
                 "returns": returns, "after_deviation": after_dev, "test": "spike"},
            )

    # ----------------------------------------------------------------- stuck
    def _stuck(self, x, t, z, idx, prec, bounded=False):
        p = self.p
        n = len(x)
        dz = np.diff(z)
        with np.errstate(divide="ignore", invalid="ignore"):
            grad = np.where(np.abs(dz) > 1.0, np.abs(np.diff(x)) / np.abs(dz), np.nan)
        sd = diff_scale(x, prec, p["scale_window"])
        for s, e in _value_runs(x, prec, p["stuck_min_len"]):
            w = p["stuck_gradient_window"]
            around = np.r_[grad[max(0, s - w) : max(0, s - 1)], grad[min(n - 1, e + 1) : min(n - 1, e + 1 + w)]]
            g = float(np.nanmedian(around)) if np.isfinite(around).any() else 0.0
            dz_run = float(abs(z[e] - z[s])) if np.isfinite(z[e] - z[s]) else 0.0
            elapsed = float(t[e] - t[s])
            expected = g * dz_run
            noise = float(np.median(np.r_[sd[max(0, s - w) : s], sd[e + 1 : e + 1 + w]])) if n > e - s + 1 else prec
            med_run = float(np.nanmedian(x[s : e + 1]))
            at_limit = bounded and (med_run >= 99.5 or med_run <= 0.5)  # RH pinned at 0 or 100 %
            # Expected change in units of local sample-to-sample variability, plus
            # a slow term for sheer duration. At a physical limit the gradient
            # argument does not apply, so only duration counts.
            time_term = elapsed / p["stuck_time_scale_s"]
            score = time_term if at_limit else expected / max(noise, prec) + time_term
            yield Candidate(
                int(idx[s]), int(idx[e]), float(score), "review" if at_limit else "stuck",
                f"held {x[s]:.1f}±{prec} for {elapsed:.0f} s over {dz_run:.0f} m; "
                f"local gradient implies ~{expected:.1f} change"
                + ("; RH pinned at a physical limit (saturation or dry floor)" if at_limit else ""),
                {"value": float(x[s]), "elapsed_s": elapsed, "dz_m": dz_run,
                 "local_gradient_per_m": g, "expected_change": expected, "local_step_scale": noise,
                 "at_physical_limit": at_limit, "test": "stuck"},
            )

    # ---------------------------------------------------------------- shifts
    def _shifts(self, x, t, comp, idx, prec, comp_name):
        p = self.p
        n = len(x)
        if n < 2 * p["shift_context"] + p["shift_min_len"]:
            return
        jz = _jump_z(x, prec)
        comp_ok = np.isfinite(comp).all()
        cjz = _jump_z(comp, self.precision.get(comp_name, PRECISION[comp_name])) if comp_ok else np.zeros_like(jz)
        big = np.flatnonzero(np.abs(jz) >= p["jump_min_z"])
        pairs = []
        for ki, k in enumerate(big):
            s = k + 1
            # only jumps that can close a shift of allowed length (big is sorted)
            hi = np.searchsorted(big, s + p["shift_max_len"] - 1, side="right")
            for m in big[ki + 1 : hi]:
                e = m
                L = e - s + 1
                if L < p["shift_min_len"] or L > p["shift_max_len"]:
                    continue
                if np.sign(jz[k]) == np.sign(jz[m]):
                    continue
                c = p["shift_context"]
                b0, a1 = max(0, s - c), min(n, e + 1 + c)
                if s - b0 < 3 or a1 - (e + 1) < 3:
                    continue
                tb, xb = t[b0:s], x[b0:s]
                ta, xa = t[e + 1 : a1], x[e + 1 : a1]
                tba, xba = np.r_[tb, ta], np.r_[xb, xa]
                coef = np.polyfit(tba, xba, 1)
                bg = xba - np.polyval(coef, tba)
                scale = max(MAD_K * float(np.median(np.abs(bg - np.median(bg)))), prec)
                during = x[s : e + 1] - np.polyval(coef, t[s : e + 1])
                level = float(np.median(during))
                if level == 0:
                    continue
                consistency = float(np.mean(np.sign(during) == np.sign(level)))
                score = abs(level) / scale * consistency
                # does it come back? extrapolate the "before" trend over the event
                cb = np.polyfit(tb, xb, 1)
                after_dev = float(np.median(xa - np.polyval(cb, ta)))
                returns = abs(after_dev) < 0.5 * abs(level)
                comp_jump = bool(max(abs(cjz[k]), abs(cjz[m])) >= p["companion_jump_z"])
                pairs.append((score, s, e, level, consistency, returns, after_dev, comp_jump, scale))
        pairs.sort(key=lambda r: -r[0])
        kept: list[tuple[int, int]] = []
        for score, s, e, level, cons, returns, after_dev, comp_jump, scale in pairs:
            if any(not (e < a or s > b) for a, b in kept):
                continue
            kept.append((s, e))
            why = []
            if not returns:
                why.append("does not return to the earlier trend (step or layer?)")
            if comp_jump:
                why.append(f"{comp_name} jumps at the same time (possible cloud/layer boundary)")
            kind = "shift" if returns and not comp_jump else "review"
            yield Candidate(
                int(idx[s]), int(idx[e]), float(score), kind,
                f"displaced {level:+.1f} for {e - s + 1} samples, then "
                + ("returns" if returns else f"stays {after_dev:+.1f} off")
                + ("; " + "; ".join(why) if why else ""),
                {"level": level, "consistency": cons, "returns": returns,
                 "after_deviation": after_dev, "companion_jump": comp_jump, "scale": scale,
                 "n_samples": e - s + 1, "test": "shift"},
            )
