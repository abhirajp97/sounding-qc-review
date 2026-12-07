"""Regenerate the annotated real-data example figures in results/examples/.

    uv run python scripts/make_examples.py

Needs the SNOWIE files in data/snowie and a frozen model (sqcr benchmark).
Each figure shows the original readings around one event, the samples the
tool flagged (filled markers), and samples the archive marked questionable
or bad (x marks).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sqcr.ingest import load_flights
from sqcr.review import load_model, review_flight

OUT = Path("results/examples")
CASES = [
    # (file stem, flight id prefix, window start, window end, title)
    ("1_plausible_fault", "201701080600", 0, 14,
     "Plausible fault: RH 38 % at release, 76 % ten seconds and 19 m later"),
    ("2_atmospheric_feature", "201703071730", 56, 84,
     "Atmospheric feature: cloud-top inversion flagged as a temperature 'excursion'"),
    ("3_ambiguous", "201701312230", 0, 24,
     "Ambiguous: +8.5 °C in ~110 m at 1.3 km. Archive says bad; valley cold pool is plausible"),
    ("4_failure_wetbulbing", "201703091330", 80, 118,
     "Failure: documented wet-bulbing near 540 hPa, not flagged by the tool"),
]
COLORS = {"temp_c": "#c2410c", "rh_pct": "#1d4ed8"}


def main() -> None:
    det, model, _ = load_model(Path("configs/model_B_robust.json"))
    flights = {f.flight_id: f for f in load_flights("data/snowie")}
    OUT.mkdir(parents=True, exist_ok=True)
    for stem, prefix, a, b, title in CASES:
        f = next(v for k, v in flights.items() if k.startswith(prefix))
        df = f.data
        ev = review_flight(f, det, model)
        w = df.iloc[a : b + 1]
        t = w["time_s"] / 60.0
        fig, axes = plt.subplots(3, 1, figsize=(9, 6.4), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 3, 1.6]})
        for ax, ch, q, label in ((axes[0], "temp_c", "q_t", "Temperature (°C)"),
                                 (axes[1], "rh_pct", "q_rh", "Relative humidity (%)")):
            ax.plot(t, w[ch], "-o", color=COLORS[ch], ms=3.5, lw=1.2, mfc="white")
            bad = w[q].isin([2.0, 3.0])
            ax.plot(t[bad], w[ch][bad], "x", color="black", ms=8, mew=1.6, label="archive: questionable/bad")
            for r in ev[(ev["channel"] == ch) & (ev["end_idx"] >= a) & (ev["start_idx"] <= b)].itertuples():
                sel = (w["orig_idx"] >= r.start_idx) & (w["orig_idx"] <= r.end_idx)
                ax.plot(t[sel], w[ch][sel], "o", color=COLORS[ch], ms=7,
                        alpha=1.0 if r.in_shortlist else 0.35)
                ax.axvspan(t[sel].min() - 0.06, t[sel].max() + 0.06, color=COLORS[ch],
                           alpha=0.12 if r.in_shortlist else 0.05)
                ax.annotate(f"#{r.rank} {r.kind}" + ("" if r.in_shortlist else " (full list)"),
                            (t[sel].max() + 0.08, w[ch][sel].iloc[-1]), fontsize=8.5, color=COLORS[ch])
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
        axes[2].plot(t, w["height_m"], "-o", color="#555", ms=2.5, lw=1)
        axes[2].set_ylabel("Height (m)")
        axes[2].set_xlabel("Time since launch (min)")
        axes[2].grid(alpha=0.3)
        h, l = axes[0].get_legend_handles_labels()
        h2, l2 = axes[1].get_legend_handles_labels()
        if h or h2:
            axes[0].legend((h or h2)[:1], (l or l2)[:1], loc="best", fontsize=8)
        fig.suptitle(title, fontsize=10.5)
        fig.text(0.01, 0.005, f"SNOWIE UIUC radiosonde {f.flight_id} (UCAR/NCAR EOL, doi:10.5065/D6MS3RHD). "
                 "Filled = tool alert (faded = full list only).", fontsize=7, color="#666")
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        fig.savefig(OUT / f"{stem}.png", dpi=130)
        plt.close(fig)
        print(OUT / f"{stem}.png")


if __name__ == "__main__":
    main()
