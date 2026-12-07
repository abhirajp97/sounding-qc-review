"""One-to-one matching of alerts to injected events.

Per flight and channel, an alert and an injected event match when their
intersection over union (inclusive sample intervals) is at least 0.5.
Pairs are assigned greedily by IoU, so each alert and each event is used
at most once. Injected events that overlap an alert but fall short of the
IoU bar are recorded as near misses.
"""

from __future__ import annotations

import pandas as pd


def iou(a0: int, a1: int, b0: int, b1: int) -> float:
    inter = min(a1, b1) - max(a0, b0) + 1
    if inter <= 0:
        return 0.0
    union = (a1 - a0 + 1) + (b1 - b0 + 1) - inter
    return inter / union


def match(alerts: pd.DataFrame, truth: pd.DataFrame, min_iou: float = 0.5) -> pd.DataFrame:
    """Return ``truth`` with columns matched, matched_event_id, best_iou, near_miss."""
    out = truth.copy()
    out["matched"] = False
    out["matched_event_id"] = None
    out["matched_kind"] = None
    out["best_iou"] = 0.0
    if len(truth) == 0:
        return out
    groups = alerts.groupby(["flight_id", "channel"]) if len(alerts) else {}
    for (fid, ch), tr in out.groupby(["flight_id", "channel"]):
        if len(alerts) == 0 or (fid, ch) not in groups.groups:
            continue
        al = groups.get_group((fid, ch))
        pairs = []
        for ti, t in tr.iterrows():
            for ai, a in al.iterrows():
                v = iou(int(t["start"]), int(t["end"]), int(a["start_idx"]), int(a["end_idx"]))
                if v > 0:
                    pairs.append((v, ti, ai))
                    if v > out.at[ti, "best_iou"]:
                        out.at[ti, "best_iou"] = v
        used_t, used_a = set(), set()
        for v, ti, ai in sorted(pairs, key=lambda r: -r[0]):
            if v < min_iou or ti in used_t or ai in used_a:
                continue
            used_t.add(ti)
            used_a.add(ai)
            out.at[ti, "matched"] = True
            out.at[ti, "matched_event_id"] = al.at[ai, "event_id"]
            out.at[ti, "matched_kind"] = al.at[ai, "kind"]
    out["near_miss"] = (~out["matched"]) & (out["best_iou"] > 0)
    return out


def recall_table(matched: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = matched.groupby(by)["matched"]
    t = pd.DataFrame({"n_events": g.size(), "n_found": g.sum()})
    t["recall"] = (t["n_found"] / t["n_events"]).round(3)
    return t.reset_index()
