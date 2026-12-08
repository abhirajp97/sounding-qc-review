"""Walk through WindBorne alerts: plot the measurements around chosen alerts.

Figures go to out/windborne_walkthrough/ (gitignored): they show WindBorne
observations, which are not ours to redistribute.

    uv run python scripts/windborne_walkthrough.py data/windborne/raw
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sqcr.detectors import Baseline, Robust
from sqcr.phases import label_phases, vertical_speed
from sqcr.transfer import alerts_for
from sqcr.windborne import load_observations, to_flights

OUT = Path("out/windborne_walkthrough")


def models():
    mA = json.loads(Path("configs/model_A_baseline.json").read_text())
    mB = json.loads(Path("configs/model_B_robust.json").read_text())
    return (Baseline.from_dict(mA), mA["threshold"]), (Robust.from_dict(mB), mB["threshold"])


def plot(f, ev, others, title, path, pad_s=1800.0):
    d = f.data
    t = d["time_s"].to_numpy(float)
    t0, t1 = ev["time_start_s"] - pad_s, ev["time_end_s"] + pad_s
    m = (t >= t0) & (t <= t1)
    tm = (t[m] - ev["time_start_s"]) / 60
    w = vertical_speed(d)[m]
    fig, ax = plt.subplots(4, 1, figsize=(8, 8), sharex=True, dpi=130)
    for a_, col, lab in zip(ax, ["temp_c", "rh_pct", "height_m"], ["temperature (°C)", "RH (%)", "altitude (m)"]):
        a_.plot(tm, d[col].to_numpy(float)[m], ".-", ms=2.5, lw=0.7, color="k")
        a_.set_ylabel(lab)
    ax[3].plot(tm, w, color="0.3", lw=0.8)
    ax[3].axhspan(-1, 1, color="0.9")
    ax[3].set_ylabel("vertical speed (m/s)\n(grey = level)")
    ax[3].set_xlabel("minutes from alert start")
    for _, o in others.iterrows():
        if o["time_end_s"] < t0 or o["time_start_s"] > t1:
            continue
        row = 0 if o["channel"] == "temp_c" else 1
        color = "tab:blue" if o["method"].startswith("A") else "tab:orange"
        ax[row].axvspan((o["time_start_s"] - ev["time_start_s"]) / 60, (o["time_end_s"] - ev["time_start_s"]) / 60 + 1 / 6,
                        color=color, alpha=0.25, lw=0)
    ax[3].set_xlim(tm.min(), tm.max())
    ax[0].set_title(title, fontsize=9)
    fig.text(0.01, 0.005, "shaded: blue = A alert, orange = B alert", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(folder: Path):
    OUT.mkdir(parents=True, exist_ok=True)
    flights = {f.flight_id: f for f in to_flights(load_observations(folder))}
    (A, tA), (B, tB) = models()
    a, _ = alerts_for(list(flights.values()), A, tA)
    b, _ = alerts_for(list(flights.values()), B, tB)
    bs, _ = alerts_for(list(flights.values()), models()[1][0], tB, per_flight_step=True)
    both = pd.concat([a.assign(method="A"), b.assign(method="B")], ignore_index=True)
    both.drop(columns=["evidence"]).to_csv(OUT / "alerts.csv", index=False)

    # 1. A 'stuck' in level flight with no B alert overlapping: the transfer failure in one picture
    lvl = a[(a["kind"] == "stuck") & (a["phase"] == "level")].sort_values("score", ascending=False)
    for _, ev in lvl.iterrows():
        bb = b[(b["flight_id"] == ev["flight_id"]) & (b["channel"] == ev["channel"])
               & (b["end_idx"] >= ev["start_idx"]) & (b["start_idx"] <= ev["end_idx"])]
        if bb.empty:
            f = flights[ev["flight_id"]]
            plot(f, ev, both[both["flight_id"] == ev["flight_id"]],
                 f"A 'stuck' {ev['channel']} in level flight, {ev['time_end_s'] - ev['time_start_s']:.0f} s, "
                 f"{abs(ev['dz_m']):.0f} m altitude change; B silent", OUT / "1_A_stuck_level.png")
            print("1:", ev[["flight_id", "channel", "score", "reason"]].to_dict())
            break

    # 2-4. B's top alerts in level flight, one per kind
    for i, kind in enumerate(["review", "spike", "excursion"], start=2):
        top = b[(b["phase"] == "level") & (b["kind"] == kind)].sort_values("score", ascending=False)
        if top.empty:
            continue
        ev = top.iloc[0]
        f = flights[ev["flight_id"]]
        plot(f, ev, both[both["flight_id"] == ev["flight_id"]],
             f"B '{kind}' {ev['channel']} in level flight: {ev['reason'][:110]}", OUT / f"{i}_B_{kind}_level.png",
             pad_s=900.0)
        print(f"{i}:", ev[["flight_id", "channel", "score", "reason", "evidence"]].to_dict())

    # 5-6. What is left once B knows the instrument's step: its top alerts in level flight and descent
    bs.drop(columns=["evidence"]).to_csv(OUT / "alerts_B_step.csv", index=False)
    for i, ph in enumerate(["level", "descent", "ascent"], start=5):
        top = bs[bs["phase"] == ph].sort_values("score", ascending=False)
        if top.empty:
            continue
        ev = top.iloc[0]
        f = flights[ev["flight_id"]]
        plot(f, ev, pd.concat([both[both["flight_id"] == ev["flight_id"]], bs[bs["flight_id"] == ev["flight_id"]].assign(method="B")]),
             f"B + instrument step, top {ph} alert: {ev['kind']} {ev['channel']}: {ev['reason'][:90]}",
             OUT / f"{i}_Bstep_top_{ph}.png", pad_s=900.0)
        print(f"{i}:", ev[["flight_id", "channel", "kind", "score", "reason", "evidence"]].to_dict())


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/windborne/raw"))
