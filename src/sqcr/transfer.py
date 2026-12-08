"""Transfer test: run detectors frozen on SNOWIE radiosondes on WindBorne flights.

Question: does a detector built on conventional, always-ascending
radiosondes mistake normal long-duration balloon behaviour (holding
altitude, descending) or a different instrument for sensor faults?

Nothing is refitted on WindBorne data. Two things are reported per method:
alerts per flight-hour by flight phase, channel and kind; and the same
numbers on SNOWIE as a reference. One informed variant is added: method B
told the instrument's actual reporting step (measured from the data), which
is sensor metadata rather than tuning.

Only aggregate tables are written. WindBorne observations are not ours to
redistribute and stay in the gitignored data/ folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .channels import CHANNELS, PRECISION
from .detectors import Baseline, Robust
from .ingest import Flight, load_flights
from .intervals import to_events
from .phases import ASCENT, DESCENT, LEVEL, label_phases
from .segments import segment_ids

PHASES = (ASCENT, DESCENT, LEVEL)
MAX_DT_S = 60.0  # longer steps are gaps and do not count as observed time


def reporting_step(x: np.ndarray) -> float:
    """Typical size of a non-zero change between consecutive reported values.

    For a coarsely quantised, held-value instrument this is one quantum: the
    smallest change the sensor can show. It is read from the data alone (no
    labels, no alerts) and describes the instrument, not the atmosphere.
    """
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan")
    d = np.abs(np.diff(x))
    d = d[d > 1e-9]
    return float(np.median(d)) if len(d) else float("nan")


def repeat_share(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float((np.diff(x) == 0).mean()) if len(x) > 2 else float("nan")


def observed_hours(df: pd.DataFrame, channel: str, phases: np.ndarray) -> dict[str, float]:
    t = df["time_s"].to_numpy(float)
    ok = np.isfinite(df[channel].to_numpy(float))
    dt = np.r_[np.diff(t), 0.0]
    dt = np.where((dt > 0) & (dt <= MAX_DT_S), dt, 0.0)
    return {ph: float(dt[ok & (phases == ph)].sum() / 3600.0) for ph in PHASES}


def inventory(flights: list[Flight]) -> pd.DataFrame:
    rows = []
    for f in flights:
        d = f.data
        ph = label_phases(d)
        dt = np.diff(d["time_s"].to_numpy(float))
        row = {"flight_id": f.flight_id, "n_samples": len(d),
               "hours": float(np.where(dt <= MAX_DT_S, dt, 0).sum() / 3600),
               "n_gaps": int((dt > MAX_DT_S).sum()),
               "height_min_m": float(d["height_m"].min()), "height_max_m": float(d["height_m"].max())}
        shares = {p: float((ph == p).mean()) for p in PHASES}
        row.update({f"share_{p}": round(v, 3) for p, v in shares.items()})
        for ch in CHANNELS:
            x = d[ch].to_numpy(float)
            fin = x[np.isfinite(x)]
            row[f"{ch}_coverage"] = round(float(np.isfinite(x).mean()), 3)
            row[f"{ch}_step"] = round(reporting_step(x), 4)
            row[f"{ch}_repeat_share"] = round(repeat_share(x), 3)
            row[f"{ch}_n"] = int(len(fin))
        rh = d["rh_pct"].to_numpy(float)
        row["rh_pct_zero_share"] = float((rh[np.isfinite(rh)] == 0).mean()) if np.isfinite(rh).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def alerts_for(flights: list[Flight], det, threshold: float,
               per_flight_step: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All shortlist alerts plus observed hours per flight x channel x phase.

    ``per_flight_step``: tell the detector each flight's measured reporting step
    (floored at the SNOWIE precision) instead of the SNOWIE value.
    """
    alerts, hours = [], []
    for f in flights:
        if per_flight_step:
            det.precision = {ch: max(np.nan_to_num(reporting_step(f.data[ch].to_numpy(float)), nan=0.0),
                                     PRECISION[ch]) for ch in CHANNELS}
        d = f.data
        ph = label_phases(d)
        for ch in CHANNELS:
            if np.isfinite(d[ch].to_numpy(float)).sum() < 30:
                continue
            for p, h in observed_hours(d, ch, ph).items():
                hours.append({"flight_id": f.flight_id, "channel": ch, "phase": p, "hours": h})
            ev = to_events(d, ch, det.candidates(d, ch), threshold, segment_ids(d, ch), ph)
            if len(ev):
                alerts.append(ev)
    a = pd.concat(alerts, ignore_index=True) if alerts else pd.DataFrame(columns=["flight_id", "channel", "phase", "kind"])
    return a, pd.DataFrame(hours)


MIN_HOURS = 1.0  # rates over less observed time than this are left blank


def rate_table(alerts: pd.DataFrame, hours: pd.DataFrame, by=("phase",)) -> pd.DataFrame:
    by = list(by)
    hcols = [c for c in by if c in ("phase", "channel")]
    h = hours.groupby(hcols)["hours"].sum()
    n = alerts.groupby(by).size() if len(alerts) else pd.Series(dtype=float)
    t = n.rename("alerts").reset_index() if len(n) else pd.DataFrame(columns=by + ["alerts"])
    if len(t) == 0:
        t = h.reset_index().assign(alerts=0)
    t = t.merge(h.reset_index(), on=hcols, how="right").fillna({"alerts": 0})
    t["alerts_per_hour"] = (t["alerts"] / t["hours"].where(t["hours"] >= MIN_HOURS)).round(3)
    t["hours"] = t["hours"].round(1)
    return t


def plot_rates(by_phase: pd.DataFrame, by_kind: pd.DataFrame, path: Path) -> None:
    """Alerts per channel-hour by phase: SNOWIE reference vs WindBorne, stacked by kind."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = list(by_phase["method"].unique())
    kinds = ["stuck", "spike", "excursion", "shift", "review"]
    colors = dict(zip(kinds, ["#4c72b0", "#dd8452", "#937860", "#8172b3", "#55a868"]))
    fig, axes = plt.subplots(1, len(methods), figsize=(4.6 * len(methods), 3.6), sharey=True, dpi=130)
    for ax, m in zip(np.atleast_1d(axes), methods):
        bars = [("SNOWIE\nascent", "SNOWIE", ASCENT)] + [(f"WindBorne\n{p}", "WindBorne", p) for p in PHASES]
        if m.endswith("instrument step"):  # the variant was not run on SNOWIE; show B's SNOWIE reference
            bars[0] = ("SNOWIE\nascent (B)", "SNOWIE", ASCENT)
        for i, (lab, src, ph) in enumerate(bars):
            mm = "B_robust (frozen)" if (src == "SNOWIE" and m.endswith("instrument step")) else m
            hp = by_phase[(by_phase["method"] == mm) & (by_phase["data"] == src) & (by_phase["phase"] == ph)]
            h = float(hp["hours"].sum())
            if h < MIN_HOURS:
                ax.text(i, 0.1, "n/a", ha="center", fontsize=8, color="0.4")
                continue
            k = by_kind[(by_kind["method"] == mm) & (by_kind["data"] == src) & (by_kind["phase"] == ph)] if len(by_kind) else by_kind
            bottom = 0.0
            for kd in kinds:
                v = float(k.loc[k["kind"] == kd, "alerts"].sum()) / h if len(k) else 0.0
                ax.bar(i, v, bottom=bottom, color=colors[kd], width=0.65, label=kd if i == 1 else None)
                bottom += v
            ax.text(i, bottom, f"{bottom:.1f}/h\n{h:.0f} h", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8)
        ax.set_title({"A_baseline (frozen)": "A: fixed thresholds", "B_robust (frozen)": "B: robust, frozen",
                      "B_robust + instrument step": "B + measured reporting step"}.get(m, m), fontsize=10, pad=14)
        ax.grid(axis="y", alpha=0.25)
    np.atleast_1d(axes)[0].set_ylim(0, 1.2 * np.nanmax(by_phase.loc[by_phase["hours"] >= MIN_HOURS, "alerts_per_hour"]))
    np.atleast_1d(axes)[0].set_ylabel("alerts per channel-hour")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    if not handles:
        handles, labels = np.atleast_1d(axes)[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=7, frameon=False, ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def run(windborne_dir: Path, snowie_dir: Path, out: Path, config_dir: Path = Path("configs"), log=print) -> dict:
    from .benchmark import _md
    from .windborne import load_observations, to_flights

    out.mkdir(parents=True, exist_ok=True)
    wb = to_flights(load_observations(windborne_dir))
    sn = load_flights(snowie_dir)
    log(f"WindBorne: {len(wb)} missions; SNOWIE: {len(sn)} flights")

    inv = inventory(wb)
    steps = {ch: float(np.nanmedian(inv[f"{ch}_step"])) for ch in CHANNELS}
    sinv = inventory(sn)
    log("median reporting step  WindBorne: " + ", ".join(f"{k} {v:.3f}" for k, v in steps.items())
        + "  SNOWIE: " + ", ".join(f"{k} {np.nanmedian(sinv[k + '_step']):.3f}" for k in CHANNELS))

    mA = json.loads((config_dir / "model_A_baseline.json").read_text())
    mB = json.loads((config_dir / "model_B_robust.json").read_text())
    methods = {
        "A_baseline (frozen)": (Baseline.from_dict(mA), mA["threshold"]),
        "B_robust (frozen)": (Robust.from_dict(mB), mB["threshold"]),
    }
    methods["B_robust + instrument step"] = (Robust.from_dict(mB), mB["threshold"])

    summary, by_phase, by_kind, conc = [], [], [], []
    for name, (det, thr) in methods.items():
        for src, flights in (("SNOWIE", sn), ("WindBorne", wb)):
            if src == "SNOWIE" and name.endswith("instrument step"):
                continue
            a, h = alerts_for(flights, det, thr, per_flight_step=name.endswith("instrument step"))
            tot_h = h["hours"].sum()
            summary.append({"method": name, "data": src, "flights": len(flights),
                            "observed_channel_hours": round(tot_h, 1), "alerts": len(a),
                            "alerts_per_hour": round(len(a) / tot_h, 3) if tot_h else np.nan})
            if src == "WindBorne" and len(a):
                per = a.groupby("flight_id").size().sort_values(ascending=False)
                conc.append({"method": name, "missions_with_alerts": int(len(per)),
                             "missions_observed": int(h["flight_id"].nunique()),
                             "share_top_1": round(per.iloc[:1].sum() / len(a), 3),
                             "share_top_3": round(per.iloc[:3].sum() / len(a), 3),
                             "share_top_10pct": round(per.iloc[:max(1, len(per) // 10)].sum() / len(a), 3)})
            bp = rate_table(a, h, ["phase"]).assign(method=name, data=src)
            by_phase.append(bp)
            if len(a):
                k = rate_table(a, h, ["phase", "channel", "kind"]).assign(method=name, data=src)
                by_kind.append(k)
            log(f"{name:30s} {src:9s} {len(a):6d} alerts over {tot_h:7.1f} channel-hours")
    summary = pd.DataFrame(summary)
    conc = pd.DataFrame(conc)
    by_phase = pd.concat(by_phase, ignore_index=True)
    by_kind = pd.concat(by_kind, ignore_index=True) if by_kind else pd.DataFrame()

    # aggregate-only inventory (no observation values)
    agg = {
        "missions": len(wb), "hours": round(float(inv["hours"].sum()), 1),
        "share_level": round(float(np.average(inv["share_level"], weights=inv["n_samples"])), 3),
        "share_ascent": round(float(np.average(inv["share_ascent"], weights=inv["n_samples"])), 3),
        "share_descent": round(float(np.average(inv["share_descent"], weights=inv["n_samples"])), 3),
        "missions_with_temperature": int((inv["temp_c_coverage"] > 0.05).sum()),
        "missions_with_humidity": int((inv["rh_pct_coverage"] > 0.05).sum()),
        "temperature_step_c": round(steps["temp_c"], 3), "humidity_step_pct": round(steps["rh_pct"], 3),
        "temperature_repeat_share": round(float(inv["temp_c_repeat_share"].median()), 3),
        "humidity_repeat_share": round(float(inv["rh_pct_repeat_share"].median()), 3),
        "humidity_step_pct_p90_mission": round(float(np.nanpercentile(inv["rh_pct_step"], 90)), 3),
        "humidity_exactly_zero_share": round(float(np.nansum(inv["rh_pct_zero_share"] * inv["rh_pct_n"]) / inv["rh_pct_n"].sum()), 3),
        "snowie_humidity_exactly_zero_share": round(float(np.nansum(sinv["rh_pct_zero_share"] * sinv["rh_pct_n"]) / sinv["rh_pct_n"].sum()), 3),
        "snowie_temperature_step_c": round(float(np.nanmedian(sinv["temp_c_step"])), 3),
        "snowie_humidity_step_pct": round(float(np.nanmedian(sinv["rh_pct_step"])), 3),
        "snowie_temperature_repeat_share": round(float(sinv["temp_c_repeat_share"].median()), 3),
        "snowie_humidity_repeat_share": round(float(sinv["rh_pct_repeat_share"].median()), 3),
    }
    summary.to_csv(out / "summary.csv", index=False)
    by_phase.to_csv(out / "alerts_by_phase.csv", index=False)
    by_kind.to_csv(out / "alerts_by_phase_channel_kind.csv", index=False)
    (out / "inventory_aggregate.json").write_text(json.dumps(agg, indent=2))
    rate = by_phase.pivot_table(index=["method", "data"], columns="phase", values="alerts_per_hour")
    hrs = by_phase.pivot_table(index=["method", "data"], columns="phase", values="hours")
    piv = pd.concat({"alerts per channel-hour": rate.round(2), "channel-hours": hrs.round(1)}, axis=1)
    piv.columns = [f"{p} ({k})" for k, p in piv.columns]
    piv = piv.reset_index()
    kinds = pd.DataFrame()
    if len(by_kind):
        kw = by_kind[by_kind["data"] == "WindBorne"]
        kinds = kw.pivot_table(index=["method", "phase", "channel"], columns="kind", values="alerts",
                               aggfunc="sum", fill_value=0).astype(int).reset_index()
    conc.to_csv(out / "alert_concentration.csv", index=False)
    plot_rates(by_phase, by_kind, out / "rates_by_phase.png")
    (out / "README.md").write_text(
        "# Transfer test: SNOWIE-frozen detectors on WindBorne flights\n\n"
        "Aggregates only; WindBorne observations are not redistributed. Rates are alerts per hour of\n"
        "observed data per channel (temperature and RH counted separately), split by flight phase from\n"
        "the 60 s smoothed vertical speed (level = |w| <= 1 m/s). Phases with under an hour of data\n"
        "are left blank; hours are shown next to each rate.\n\n## Data\n\n"
        + _md(pd.DataFrame([agg])) + "\n## Alerts per observed channel-hour\n\n" + _md(summary)
        + "\n## By flight phase\n\n![alerts per hour by phase](rates_by_phase.png)\n\n" + _md(piv)
        + "\n## WindBorne alerts by phase, channel and kind\n\n" + _md(kinds)
        + "\n## How concentrated are the alerts?\n\nShare of each method's WindBorne alerts coming from "
        "its busiest missions.\n\n" + _md(conc))
    log(piv.to_string(index=False))
    return {"concentration": conc, "summary": summary, "by_phase": by_phase, "by_kind": by_kind, "inventory": agg}
