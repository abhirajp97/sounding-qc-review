"""Compare the tool's alerts with the archive's own QC flags (no retuning).

The archive flags reflect NCAR/EOL's criteria (gross limits, rate-of-change
checks on T/P/ascent rate, and visual review), not ours, so neither side
is ground truth. We report counts both ways:

* alerts that overlap a sample the archive marked questionable (2) or bad (3)
  on the same channel, and
* archive-flagged runs (consecutive flagged samples on a channel) that an
  alert overlaps, broken down by whether the run coincides with an archive
  pressure flag (the archive propagates ascent-rate/pressure problems to T
  and RH, which our T/RH detectors are not designed to see).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .channels import CHANNELS
from .detectors.base import runs
from .ingest import load_flights
from .review import load_model, review_flight

QFLAG = {"temp_c": "q_t", "rh_pct": "q_rh"}
BAD = (2.0, 3.0)


def compare(data: Path, model_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    det, model, _ = load_model(model_path)
    alerts_rows, run_rows = [], []
    for f in load_flights(data):
        df = f.data
        ev = review_flight(f, det, model)
        ev = ev[ev["in_shortlist"]]
        qp = df["q_p"].isin(BAD).to_numpy()
        for ch in CHANNELS:
            q = df[QFLAG[ch]].to_numpy(dtype=float)
            flagged = np.isin(q, BAD)
            unchecked = q == 99.0
            a = ev[ev["channel"] == ch]
            for r in a.itertuples():
                s, e = r.start_idx, r.end_idx
                alerts_rows.append({"flight_id": f.flight_id, "channel": ch, "event_id": r.event_id, "kind": r.kind,
                                    "start_idx": s, "end_idx": e, "launch": s <= 3,
                                    "archive_flagged": bool(flagged[s : e + 1].any()),
                                    "archive_unchecked": bool(unchecked[s : e + 1].all())})
            for s, e in runs(flagged):
                hit = a[(a["start_idx"] <= e) & (a["end_idx"] >= s)]
                run_rows.append({"flight_id": f.flight_id, "channel": ch, "start_idx": s, "end_idx": e,
                                 "n_samples": e - s + 1, "worst_flag": float(q[s : e + 1].max()),
                                 "with_pressure_flag": bool(qp[s : e + 1].any()),
                                 "overlapped_by_alert": len(hit) > 0,
                                 "alert_ids": ";".join(hit["event_id"])})
    alerts = pd.DataFrame(alerts_rows)
    flagged_runs = pd.DataFrame(run_rows)

    def pct(n, d):
        return f"{n} / {d} ({(100 * n / d if d else 0):.0f} %)"

    summary = []
    for ch in CHANNELS:
        a = alerts[alerts["channel"] == ch] if len(alerts) else alerts
        r = flagged_runs[flagged_runs["channel"] == ch] if len(flagged_runs) else flagged_runs
        rp = r[r["with_pressure_flag"]] if len(r) else r
        ro = r[~r["with_pressure_flag"]] if len(r) else r
        summary.append({
            "channel": ch,
            "tool alerts (shortlist)": len(a),
            "alerts overlapping an archive Q/B flag": pct(int(a["archive_flagged"].sum()), len(a)) if len(a) else "0",
            "alerts at launch (samples 0-3)": int(a["launch"].sum()) if len(a) else 0,
            "archive-flagged runs": len(r),
            "runs caught by an alert": pct(int(r["overlapped_by_alert"].sum()), len(r)) if len(r) else "0",
            "runs with a pressure/ascent flag": len(rp),
            "  of those caught": pct(int(rp["overlapped_by_alert"].sum()), len(rp)) if len(rp) else "0",
            "runs on T/RH alone": len(ro),
            "  of those caught ": pct(int(ro["overlapped_by_alert"].sum()), len(ro)) if len(ro) else "0",
        })
    return pd.DataFrame(summary), alerts, flagged_runs


def write(data: Path, model_path: Path, out: Path, log=print) -> pd.DataFrame:
    from .benchmark import _md

    summary, alerts, flagged = compare(data, model_path)
    out.mkdir(parents=True, exist_ok=True)
    alerts.to_csv(out / "tool_alerts_vs_archive.csv", index=False)
    flagged.to_csv(out / "archive_flagged_runs.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    t = summary.set_index("channel").T.reset_index().rename(columns={"index": ""})
    (out / "README.md").write_text(
        "# Tool alerts vs. archive QC flags (SNOWIE, all 34 flights)\n\n"
        f"Frozen model `{model_path.name}`, no retuning. Archive flags: 2 = questionable, 3 = bad "
        "(NCAR/EOL automated checks plus visual review). A *run* is consecutive flagged samples on one channel.\n\n"
        + _md(t) +
        "\nThe archive propagates pressure and ascent-rate problems to T and RH flags, so many archive "
        "runs describe balloon motion rather than a T/RH sensor fault. Those are listed separately. "
        "Neither side is ground truth: the archive reflects its own review criteria.\n")
    log(t.to_string(index=False))
    return summary
