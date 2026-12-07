"""Turn scored candidates into ranked alert intervals.

1. Keep candidates scoring at or above the method's frozen threshold.
2. Where candidates overlap, keep the highest-scoring one (they are rival
   explanations of the same samples). Then merge touching flags on the same
   channel, never across a gap; the merged interval keeps the highest score,
   kind and reason.
3. Attach context (time, height and pressure range, flight phase) and a
   stable event ID derived from flight, channel and original sample indices,
   so repeated runs reproduce the same IDs.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .phases import dominant_phase, label_phases
from .segments import segment_ids

EVENT_COLUMNS = [
    "event_id", "rank", "flight_id", "channel", "kind", "score", "start_idx", "end_idx",
    "n_samples", "time_start_s", "time_end_s", "height_start_m", "height_end_m",
    "dz_m", "pressure_max_hpa", "pressure_min_hpa", "phase", "reason", "evidence", "n_merged",
]


def event_id(flight_id: str, channel: str, start: int, end: int) -> str:
    return hashlib.sha1(f"{flight_id}|{channel}|{start}|{end}".encode()).hexdigest()[:12]


def suppress(cands: pd.DataFrame) -> pd.DataFrame:
    """Non-maximum suppression: among overlapping candidates keep the strongest.

    Overlapping candidates are competing explanations of the same samples
    (e.g. a spike and a wider shift around it). Unioning them would blur a
    one-sample spike into a long interval, so the highest-scoring one wins.
    """
    if cands is None or len(cands) <= 1:
        return cands
    c = cands.sort_values(["score", "start"], ascending=[False, True])
    kept: list[tuple[int, int]] = []
    keep_idx = []
    for i, r in zip(c.index, c[["start", "end"]].itertuples(index=False)):
        if all(r.end < a or r.start > b for a, b in kept):
            kept.append((r.start, r.end))
            keep_idx.append(i)
    return cands.loc[sorted(keep_idx)]


def merge(cands: pd.DataFrame, seg: np.ndarray) -> list[dict]:
    """Suppress overlaps, then merge touching candidates within a segment."""
    if cands is None or len(cands) == 0:
        return []
    c = suppress(cands).sort_values(["start", "end"]).to_dict("records")
    out = [dict(c[0], members=[c[0]])]
    for r in c[1:]:
        cur = out[-1]
        if r["start"] <= cur["end"] + 1 and seg[r["start"]] == seg[cur["end"]]:
            cur["end"] = max(cur["end"], r["end"])
            cur["members"].append(r)
        else:
            out.append(dict(r, members=[r]))
    for m in out:
        best = max(m["members"], key=lambda r: r["score"])
        m.update(score=best["score"], kind=best["kind"], reason=best["reason"], evidence=best["evidence"])
        m["n_merged"] = len(m.pop("members"))
    return out


def count_alerts(cands: pd.DataFrame, seg: np.ndarray, tau: float) -> int:
    if cands is None or len(cands) == 0:
        return 0
    return len(merge(cands[cands["score"] >= tau], seg))


def to_events(df: pd.DataFrame, channel: str, cands: pd.DataFrame, tau: float,
              seg: np.ndarray | None = None, phases: np.ndarray | None = None) -> pd.DataFrame:
    if seg is None:
        seg = segment_ids(df, channel)
    if cands is None or len(cands) == 0:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    merged = merge(cands[cands["score"] >= tau], seg)
    if not merged:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    if phases is None:
        phases = label_phases(df)
    fid = str(df["flight_id"].iat[0])
    t = df["time_s"].to_numpy(dtype=float)
    z = df["height_m"].to_numpy(dtype=float)
    p = df["pressure_hpa"].to_numpy(dtype=float)
    oi = df["orig_idx"].to_numpy()
    rows = []
    for m in merged:
        s, e = int(m["start"]), int(m["end"])
        rows.append({
            "event_id": event_id(fid, channel, int(oi[s]), int(oi[e])),
            "flight_id": fid, "channel": channel, "kind": m["kind"], "score": float(m["score"]),
            "start_idx": int(oi[s]), "end_idx": int(oi[e]), "n_samples": e - s + 1,
            "time_start_s": float(t[s]), "time_end_s": float(t[e]),
            "height_start_m": float(z[s]), "height_end_m": float(z[e]), "dz_m": float(z[e] - z[s]),
            "pressure_max_hpa": float(np.nanmax(p[s : e + 1])) if np.isfinite(p[s : e + 1]).any() else np.nan,
            "pressure_min_hpa": float(np.nanmin(p[s : e + 1])) if np.isfinite(p[s : e + 1]).any() else np.nan,
            "phase": dominant_phase(phases, s, e), "reason": m["reason"],
            "evidence": json.dumps(m["evidence"], default=float, sort_keys=True),
            "n_merged": m["n_merged"],
        })
    out = pd.DataFrame(rows)
    out["rank"] = 0
    return out[EVENT_COLUMNS]


def rank_events(events: pd.DataFrame) -> pd.DataFrame:
    if len(events) == 0:
        return events
    ev = events.sort_values(["score", "event_id"], ascending=[False, True]).reset_index(drop=True)
    ev["rank"] = np.arange(1, len(ev) + 1)
    return ev


def calibrate_threshold(cand_sets: list[tuple[pd.DataFrame, np.ndarray]], n_flights: int,
                        budget: float) -> tuple[float, float]:
    """Smallest threshold whose mean alerts per flight is <= budget.

    ``cand_sets`` holds (candidates, segment ids) for each flight x channel of
    the unmodified validation flights.
    """
    scores = np.unique(np.concatenate([c["score"].to_numpy(dtype=float) for c, _ in cand_sets if len(c)] or [np.array([1.0])]))
    def rate(tau):
        return sum(count_alerts(c, s, tau) for c, s in cand_sets) / n_flights
    lo, hi = 0, len(scores) - 1
    if rate(scores[lo]) <= budget:
        return float(scores[lo]), rate(scores[lo])
    while lo < hi:  # rate is non-increasing in tau (up to merge effects)
        mid = (lo + hi) // 2
        if rate(scores[mid]) <= budget:
            hi = mid
        else:
            lo = mid + 1
    tau = float(scores[lo])
    return tau, rate(tau)
