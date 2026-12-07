"""Review flights with a frozen model: ranked event CSV + standalone HTML report per flight.

The *shortlist* is every event at or above the frozen review threshold (the
one calibrated to ~2 alerts per unmodified validation flight). The *full
list* adds events down to a lower threshold (~5x the budget) so a reviewer
can look further when a flight warrants it. Raw observations are read, never
written.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .channels import CHANNELS
from .detectors import Baseline, Robust
from .ingest import Flight, load_flights
from .intervals import EVENT_COLUMNS, rank_events, to_events
from .phases import label_phases, vertical_speed
from .segments import cadence_s, segment_ids

MODEL_CLASSES = {"A_baseline": Baseline, "B_robust": Robust}
DEFAULT_MODEL = Path("configs/model_B_robust.json")

KIND_HELP = {
    "spike": "One or two samples jump away from their neighbours and come straight back.",
    "excursion": "A short run of samples (3-4) leaves its neighbours and comes back.",
    "stuck": "The reading stays within one reporting step while the balloon moves through air where it should have changed.",
    "shift": "The signal jumps, stays displaced for several samples, then returns to its earlier trend.",
    "review": "Abrupt change that a real atmospheric feature could also explain (does not return, coincides with a jump in the other channel, or RH pinned at 0/100 %). Inspect before calling it a sensor fault.",
    "unclassified": "Unusual by the ML score, but no rule explains it.",
}


def load_model(path: Path = DEFAULT_MODEL):
    model = json.loads(Path(path).read_text())
    det = MODEL_CLASSES[model["method"]].from_dict(model)
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
    return det, model, digest


def review_flight(f: Flight, det, model: dict) -> pd.DataFrame:
    df = f.data
    phases = label_phases(df)
    parts = []
    for ch in CHANNELS:
        seg = segment_ids(df, ch)
        cands = det.candidates(df, ch)
        parts.append(to_events(df, ch, cands, model["list_threshold"], seg, phases))
    parts = [p for p in parts if len(p)]
    ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=EVENT_COLUMNS)
    ev = rank_events(ev)
    ev["in_shortlist"] = ev["score"] >= model["threshold"]
    ev["expected_per_flight_at_or_above"] = [
        json.loads(e).get("expected_per_flight_at_or_above", np.nan) if isinstance(e, str) else np.nan
        for e in ev["evidence"]
    ]
    ev.insert(0, "source_file", f.meta.get("source_file"))
    return ev


def flight_summary(f: Flight) -> dict:
    df = f.data
    ph = label_phases(df)
    w = vertical_speed(df)
    vals, counts = np.unique(ph, return_counts=True)
    return {
        "flight_id": f.flight_id, "source_file": f.meta.get("source_file"),
        "release_utc": f.meta.get("release_utc"), "site": f.meta.get("site"),
        "sonde": f.meta.get("sonde") or f.meta.get("Radiosonde Type"),
        "n_samples": int(len(df)), "cadence_s": cadence_s(df["time_s"].to_numpy(float)),
        "duration_min": round(float(df["time_s"].max() - df["time_s"].min()) / 60.0, 1),
        "max_height_m": round(float(df["height_m"].max()), 0),
        "median_ascent_ms": round(float(np.nanmedian(w)), 2) if np.isfinite(w).any() else None,
        "phase_share": {str(v): round(int(c) / len(df), 3) for v, c in zip(vals, counts)},
    }


def run_review(target: Path, out: Path, model_path: Path = DEFAULT_MODEL, log=print) -> pd.DataFrame:
    from .report import render_flight, render_index

    det, model, digest = load_model(model_path)
    flights = load_flights(target)
    out.mkdir(parents=True, exist_ok=True)
    index_rows = []
    for f in flights:
        ev = review_flight(f, det, model)
        summ = flight_summary(f)
        csv_path = out / f"{f.flight_id}_events.csv"
        ev.to_csv(csv_path, index=False)
        html = render_flight(f, summ, ev, model, digest)
        (out / f"{f.flight_id}.html").write_text(html)
        top = ev[ev["in_shortlist"]].head(1)
        index_rows.append({**summ, "n_shortlist": int(ev["in_shortlist"].sum()), "n_full": len(ev),
                           "top_event": (f"{top['channel'].iat[0]} {top['kind'].iat[0]} @ {top['time_start_s'].iat[0] / 60:.1f} min"
                                         if len(top) else "")})
        log(f"{f.flight_id}: {int(ev['in_shortlist'].sum())} shortlisted, {len(ev)} in full list -> {csv_path.name}")
    idx = pd.DataFrame(index_rows)
    idx.drop(columns=["phase_share"]).to_csv(out / "flights.csv", index=False)
    if len(flights) > 1:
        (out / "index.html").write_text(render_index(idx, model, digest))
    return idx
