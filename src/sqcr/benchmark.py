"""Reproducible detector comparison.

Order of operations (each step only sees what it is allowed to see):

1. Assign whole launch days to train / validation / test with a fixed seed,
   *before* any copies are made, so every version of a flight stays in one
   split. Saved to ``configs/split.yaml``.
2. Make injected copies of validation and test flights (seeded; labels saved).
3. Fit detectors on unmodified *training* flights (only C learns anything).
4. On unmodified *validation* flights, pick each method's score threshold so
   it raises at most ``budget`` alerts per flight on average.
5. Freeze thresholds + parameters to ``configs/frozen.yaml``.
6. Only then score *test* flights: recall on injected copies, and the actual
   review burden on the unmodified test flights, reported separately.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .channels import CHANNELS
from .detectors import Baseline, IForest, Robust
from .evaluate import match, recall_table
from .ingest import load_flights
from .inject import DEFAULT_CFG, build_copies
from .intervals import calibrate_threshold, rank_events, to_events
from .phases import label_phases
from .segments import segment_ids

DEFAULT_SEED = 20170108
SPLIT_FRACTIONS = (0.5, 0.25, 0.25)
LIST_BUDGET_FACTOR = 5  # the full list in a report shows ~5x the review budget


def flight_day(df: pd.DataFrame, meta: dict) -> str:
    return str(meta.get("release_utc") or "")[:10] or str(df["flight_id"].iat[0])[:8]


def make_split(days: list[str], seed: int, fractions=SPLIT_FRACTIONS) -> dict[str, list[str]]:
    days = sorted(set(days))
    rng = np.random.default_rng(seed)
    order = [days[i] for i in rng.permutation(len(days))]
    n_val = max(1, round(fractions[1] * len(days)))
    n_test = max(1, round(fractions[2] * len(days)))
    return {
        "train": sorted(order[n_val + n_test :]),
        "validation": sorted(order[:n_val]),
        "test": sorted(order[n_val : n_val + n_test]),
    }


TRADEOFF_BUDGETS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def detectors(seed: int):
    return [Baseline(), Robust(), IForest(use_context=True, seed=seed), IForest(use_context=False, seed=seed)]


def _prep(dfs: list[pd.DataFrame]):
    """Precompute segment ids and phases per flight x channel."""
    prep = {}
    for df in dfs:
        fid = str(df["flight_id"].iat[0])
        ph = label_phases(df)
        for ch in CHANNELS:
            prep[(fid, ch)] = (df, segment_ids(df, ch), ph)
    return prep


def _candidates(det, prep):
    return {k: det.candidates(df, k[1]) for k, (df, _, _) in prep.items()}


def _events(cands, prep, tau):
    parts = [to_events(prep[k][0], k[1], c, tau, prep[k][1], prep[k][2]) for k, c in cands.items()]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=["flight_id", "channel", "start_idx", "end_idx", "event_id", "kind", "score"])
    return pd.concat(parts, ignore_index=True)


def _context_tags(alerts: pd.DataFrame, flights: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Tag alerts on original flights with nearby atmospheric features and archive flags."""
    a = alerts.copy()
    tags = {"launch_transient": [], "near_inversion": [], "near_rh_boundary": [], "archive_flagged": []}
    for _, r in a.iterrows():
        df = flights[r["flight_id"]]
        s, e = int(r["start_idx"]), int(r["end_idx"])
        lo, hi = max(0, s - 10), min(len(df) - 1, e + 10)
        w = df.iloc[lo : hi + 1]
        dz = w["height_m"].diff()
        dT = w["temp_c"].diff()
        warming = ((dT > 0) & (dz > 0)).rolling(3).sum().max() >= 3  # >=3 consecutive warming steps
        drh = w["rh_pct"].max() - w["rh_pct"].min()
        q = "q_t" if r["channel"] == "temp_c" else "q_rh"
        flagged = df[q].iloc[s : e + 1].isin([2.0, 3.0]).any()
        tags["launch_transient"].append(s <= 3)
        tags["near_inversion"].append(bool(warming))
        tags["near_rh_boundary"].append(bool(drh >= 20.0))
        tags["archive_flagged"].append(bool(flagged))
    for k, v in tags.items():
        a[k] = v
    return a


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def run(data_dir: Path, out_dir: Path = Path("results/benchmark"), config_dir: Path = Path("configs"),
        seed: int = DEFAULT_SEED, n_copies: int = 4, budget: float = 2.0, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    flights = load_flights(data_dir)
    day_of = {f.flight_id: flight_day(f.data, f.meta) for f in flights}
    split = make_split(list(day_of.values()), seed)
    which = {d: s for s, ds in split.items() for d in ds}
    by_split = {s: [f.data for f in flights if which[day_of[f.flight_id]] == s] for s in split}
    split_doc = {
        "seed": seed, "fractions": list(SPLIT_FRACTIONS), "unit": "launch day (UTC)",
        "days": split,
        "flights": {s: sorted(str(df["flight_id"].iat[0]) for df in dfs) for s, dfs in by_split.items()},
    }
    (config_dir / "split.yaml").write_text(yaml.safe_dump(split_doc, sort_keys=False))
    log("split: " + ", ".join(f"{s}={len(split[s])} days/{len(by_split[s])} flights" for s in split))

    copies, labels = {}, {}
    for s in ("validation", "test"):
        copies[s], labels[s] = build_copies(by_split[s], n_copies, seed)
        labels[s]["split"] = s
    all_labels = pd.concat([labels["validation"], labels["test"]], ignore_index=True)
    all_labels.to_csv(out_dir / "injected_labels.csv", index=False)
    log(f"injected: {len(labels['validation'])} validation events, {len(labels['test'])} test events")

    prep = {
        "val_orig": _prep(by_split["validation"]), "val_copy": _prep(copies["validation"]),
        "test_orig": _prep(by_split["test"]), "test_copy": _prep(copies["test"]),
    }
    n_val, n_test = len(by_split["validation"]), len(by_split["test"])
    dets = detectors(seed)

    # ---- fit on train, calibrate on validation, freeze -------------------------------
    frozen = {"seed": seed, "budget_alerts_per_flight": budget, "n_copies": n_copies,
              "injection": DEFAULT_CFG, "methods": {}}
    val_results, val_orig_cands = {}, {}
    for det in dets:
        det.fit(by_split["train"])
        vo = _candidates(det, prep["val_orig"])
        val_orig_cands[det.name] = vo
        tau, rate = calibrate_threshold([(c, prep["val_orig"][k][1]) for k, c in vo.items()], n_val, budget)
        vc = _candidates(det, prep["val_copy"])
        val_alerts = _events(vc, prep["val_copy"], tau)
        val_results[det.name] = match(val_alerts, labels["validation"])
        tau_list, rate_list = calibrate_threshold([(c, prep["val_orig"][k][1]) for k, c in vo.items()], n_val,
                                                  budget * LIST_BUDGET_FACTOR)
        frozen["methods"][det.name] = {"threshold": round(tau, 6), "validation_alerts_per_flight": round(rate, 3),
                                       "list_threshold": round(tau_list, 6),
                                       "params": json.loads(json.dumps(det.params(), default=float))}
        if hasattr(det, "to_dict"):  # reviewable methods: persist everything `sqcr review` needs
            model = {**det.to_dict(), "threshold": round(tau, 6), "list_threshold": round(tau_list, 6),
                     "budget_alerts_per_flight": budget, "seed": seed,
                     "trained_on": split_doc["flights"]["train"]}
            (config_dir / f"model_{det.name}.json").write_text(json.dumps(model, indent=1, default=float))
        log(f"{det.name}: threshold {tau:.3f} -> {rate:.2f} alerts/flight on validation originals; "
            f"validation recall {val_results[det.name]['matched'].mean():.2f}")
    (config_dir / "frozen.yaml").write_text(yaml.safe_dump(frozen, sort_keys=False))
    frozen_digest = _digest(config_dir / "frozen.yaml")
    log(f"frozen config written ({frozen_digest}); scoring test flights")

    # ---- test ------------------------------------------------------------------------
    test_orig_flights = {str(df["flight_id"].iat[0]): df for df in by_split["test"]}
    summary, matched_all, orig_alerts_all, per_flight, tradeoff = [], [], [], [], []
    for det in dets:
        tau = frozen["methods"][det.name]["threshold"]
        c_orig, c_copy = _candidates(det, prep["test_orig"]), _candidates(det, prep["test_copy"])
        to = _events(c_orig, prep["test_orig"], tau)
        tc = _events(c_copy, prep["test_copy"], tau)
        # trade-off: thresholds still chosen on validation originals, one per budget
        vo = val_orig_cands[det.name]
        for b_ in TRADEOFF_BUDGETS:
            t_b, _ = calibrate_threshold([(c, prep["val_orig"][k][1]) for k, c in vo.items()], n_val, b_)
            mb = match(_events(c_copy, prep["test_copy"], t_b), labels["test"])
            tradeoff.append({"method": det.name, "validation_budget": b_, "threshold": round(t_b, 6),
                             "test_alerts_per_original_flight": round(len(_events(c_orig, prep["test_orig"], t_b)) / n_test, 3),
                             "test_recall": round(mb["matched"].mean(), 3),
                             **{f"recall_{ft}": round(g["matched"].mean(), 3) for ft, g in mb.groupby("fault_type")}})
        m = match(tc, labels["test"])
        m["method"] = det.name
        matched_all.append(m)
        if len(to):
            to = _context_tags(to, test_orig_flights)
            to["method"] = det.name
            orig_alerts_all.append(to)
        burden = len(to) / n_test
        vm = val_results[det.name]
        summary.append({
            "method": det.name, "threshold": tau,
            "val_alerts_per_flight": frozen["methods"][det.name]["validation_alerts_per_flight"],
            "val_recall": round(vm["matched"].mean(), 3),
            "test_alerts_per_original_flight": round(burden, 2),
            "test_events": len(m), "test_found": int(m["matched"].sum()),
            "test_recall": round(m["matched"].mean(), 3),
            "test_near_misses": int(m["near_miss"].sum()),
        })
        for fid, g in m.groupby("source_flight_id"):
            per_flight.append({"method": det.name, "source_flight_id": fid, "n_events": len(g),
                               "n_found": int(g["matched"].sum()),
                               "alerts_on_original": int((to["flight_id"] == fid).sum()) if len(to) else 0})

    summary = pd.DataFrame(summary)
    matched = pd.concat(matched_all, ignore_index=True)
    orig_alerts = pd.concat(orig_alerts_all, ignore_index=True) if orig_alerts_all else pd.DataFrame()
    per_flight = pd.DataFrame(per_flight)

    by_type = recall_table(matched, ["method", "fault_type"])
    by_type_sev = recall_table(matched, ["method", "fault_type", "severity"])
    by_channel = recall_table(matched, ["method", "channel", "fault_type"])
    near = matched[matched["near_miss"]].sort_values(["method", "best_iou"], ascending=[True, False])

    # ---- ship decision for the ML challenger -----------------------------------------
    b = matched[matched["method"] == "B_robust"].set_index("event_uid")["matched"]
    c = matched[matched["method"] == "C_iforest"].set_index("event_uid")
    extra = c[c["matched"] & ~b.reindex(c.index).fillna(False).astype(bool)]
    sb = summary.set_index("method")
    burden_ratio = sb.at["C_iforest", "test_alerts_per_original_flight"] / max(sb.at["B_robust", "test_alerts_per_original_flight"], 1e-9)
    n_extra_flights = extra["source_flight_id"].nunique()
    ship = bool(len(extra) > 0 and n_extra_flights >= 3 and burden_ratio <= 1.25)
    decision = {
        "events_found_by_C_not_B": int(len(extra)),
        "distinct_flights_with_extra_finds": int(n_extra_flights),
        "C_to_B_test_burden_ratio": round(float(burden_ratio), 2),
        "rule": "ship C only if it finds extra events on >=3 flights at <=1.25x B's test burden",
        "ship_ml_ranker": ship,
        "default_method": "C_iforest" if ship else "B_robust",
    }

    # ---- write -----------------------------------------------------------------------
    summary.to_csv(out_dir / "summary.csv", index=False)
    tradeoff = pd.DataFrame(tradeoff)
    tradeoff.to_csv(out_dir / "tradeoff.csv", index=False)
    _plot_tradeoff(tradeoff, out_dir / "tradeoff.png", budget)
    by_type.to_csv(out_dir / "recall_by_type.csv", index=False)
    by_type_sev.to_csv(out_dir / "recall_by_type_severity.csv", index=False)
    by_channel.to_csv(out_dir / "recall_by_channel.csv", index=False)
    per_flight.to_csv(out_dir / "per_flight.csv", index=False)
    near.to_csv(out_dir / "near_misses.csv", index=False)
    matched.to_csv(out_dir / "test_matches.csv", index=False)
    pd.concat([m.assign(method=k) for k, m in val_results.items()], ignore_index=True).to_csv(
        out_dir / "validation_matches.csv", index=False)
    if len(orig_alerts):
        orig_alerts.to_csv(out_dir / "test_original_alerts.csv", index=False)
    (out_dir / "decision.json").write_text(json.dumps(decision, indent=2))
    _write_markdown(out_dir, split_doc, frozen, summary, by_type, by_type_sev, orig_alerts, decision, near)
    log(summary.to_string(index=False))
    log(json.dumps(decision))
    return {"summary": summary, "decision": decision, "labels_digest": _digest(out_dir / "injected_labels.csv"),
            "frozen_digest": frozen_digest}


def _plot_tradeoff(t: pd.DataFrame, path: Path, budget: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"A_baseline": "A fixed thresholds", "B_robust": "B robust", "C_iforest": "C Isolation Forest",
              "C_iforest_no_context": "C without context"}
    titles = {"test_recall": "all faults", "recall_spike": "spikes", "recall_stuck": "stuck readings",
              "recall_offset": "temporary offsets"}
    cols = [c for c in ("test_recall", "recall_spike", "recall_stuck", "recall_offset") if c in t]
    fig, axes = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 3.2), sharey=True, dpi=130)
    for ax, col in zip(np.atleast_1d(axes), cols):
        for m, g in t.groupby("method", sort=False):
            g = g.sort_values("test_alerts_per_original_flight")
            ax.plot(g["test_alerts_per_original_flight"], g[col], marker="o", ms=3, lw=1.5, label=labels.get(m, m))
        ax.axvline(budget, color="0.6", lw=0.8, ls="--")
        ax.set_xscale("symlog", linthresh=0.25, base=2)
        ax.set_xlim(0, 16)
        ax.set_title(titles[col], fontsize=10)
        ax.set_xlabel("alerts per clean test flight")
        ax.grid(alpha=0.25)
    np.atleast_1d(axes)[0].set_ylabel("recall of injected faults (test)")
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _md(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "_none_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _write_markdown(out_dir, split_doc, frozen, summary, by_type, by_type_sev, orig_alerts, decision, near):
    pivot = by_type_sev.pivot_table(index=["fault_type", "severity"], columns="method",
                                    values="recall").reset_index()
    counts = by_type_sev[by_type_sev["method"] == "B_robust"][["fault_type", "severity", "n_events"]]
    pivot = pivot.merge(counts, on=["fault_type", "severity"])
    ctx = pd.DataFrame()
    if len(orig_alerts):
        ctx = orig_alerts.groupby("method")[["launch_transient", "near_inversion", "near_rh_boundary", "archive_flagged"]].sum().reset_index()
        ctx.insert(1, "alerts", orig_alerts.groupby("method").size().values)
    text = f"""# Benchmark results

Generated by `sqcr benchmark`. Split by launch day (seed {split_doc['seed']}):
{len(split_doc['days']['train'])} train / {len(split_doc['days']['validation'])} validation / {len(split_doc['days']['test'])} test days
({len(split_doc['flights']['train'])} / {len(split_doc['flights']['validation'])} / {len(split_doc['flights']['test'])} flights).
Thresholds were chosen on validation for a budget of {frozen['budget_alerts_per_flight']} alerts per unmodified flight,
frozen, and then applied to test. An injected event counts as found when an alert on the same
channel overlaps it with IoU >= 0.5 (one-to-one).

> **Caveat on this seed.** Detector design was iterated while looking at this seed's results,
> including some test-set misses, so these test numbers are optimistic. The fairer comparison is
> the repeat across 8 further seeds (new day split and new injections each), in
> [`seeds/README.md`](seeds/README.md).

## Summary (test)

{_md(summary)}
"Test alerts per original flight" is the actual review burden on unmodified test flights, which
can differ from the validation budget.

## Trade-off: recall against review burden

![recall vs alerts per flight](tradeoff.png)

Each point is a threshold picked on validation originals for a different alert budget, then scored
on test (`tradeoff.csv`). Recall levels off near 50%: loosening the threshold adds alerts on clean
flights but not the subtle injected faults, which sit inside ordinary sample-to-sample variability.

## Recall by fault type and severity (test)

Severity = injected displacement / local sample-to-sample variability (subtle < 3, moderate 3-8, obvious > 8).

{_md(pivot.round(3))}
## What the alerts on unmodified test flights sit on

Counts of alerts on original test flights that start at launch (samples 0-3), sit near a
temperature inversion or a sharp (>= 20 %) RH change, or overlap a sample the archive marked
questionable/bad. These are not counted as false positives: unmodified data is not verified good.

{_md(ctx)}
## Near misses (test, IoU between 0 and 0.5)

{_md(near[['method', 'event_uid', 'fault_type', 'severity', 'start', 'end', 'best_iou']].head(20) if len(near) else near)}
## Ship decision for the ML challenger

{_md(pd.DataFrame([decision]))}
"""
    (out_dir / "results.md").write_text(text)


def run_seeds(data_dir: Path, seeds: list[int], out_dir: Path = Path("results/benchmark/seeds"),
              n_copies: int = 4, budget: float = 2.0, log=print) -> pd.DataFrame:
    """Repeat the whole protocol (new day split + new injections) per seed.

    The primary seed's design was iterated while looking at its results, so
    other seeds are the fairer read of how the methods compare.
    """
    rows, decisions = [], []
    for sd in seeds:
        d = out_dir / str(sd)
        res = run(data_dir, d, d / "configs", seed=sd, n_copies=n_copies, budget=budget, log=lambda *_: None)
        s = res["summary"].assign(seed=sd)
        rows.append(s)
        decisions.append({"seed": sd, **res["decision"]})
        log(f"seed {sd}: " + ", ".join(f"{r.method} {r.test_recall:.2f}@{r.test_alerts_per_original_flight:.1f}"
                                        for r in s.itertuples()))
    allr = pd.concat(rows, ignore_index=True)
    agg = allr.groupby("method").agg(
        seeds=("seed", "nunique"),
        test_recall_mean=("test_recall", "mean"), test_recall_min=("test_recall", "min"),
        test_recall_max=("test_recall", "max"),
        test_burden_mean=("test_alerts_per_original_flight", "mean"),
        test_burden_min=("test_alerts_per_original_flight", "min"),
        test_burden_max=("test_alerts_per_original_flight", "max"),
    ).round(3).reset_index()
    out_dir.mkdir(parents=True, exist_ok=True)
    allr.to_csv(out_dir / "all_seeds_summary.csv", index=False)
    agg.to_csv(out_dir / "aggregate.csv", index=False)
    dec = pd.DataFrame(decisions)
    dec.to_csv(out_dir / "decisions.csv", index=False)
    (out_dir / "README.md").write_text(
        "# Benchmark across seeds\n\nEach seed redraws the launch-day split and the injected faults, then repeats "
        "fit -> calibrate on validation -> freeze -> score test.\n\n## Test recall and burden (alerts per unmodified "
        "test flight)\n\n" + _md(agg) + "\n## ML ship decision per seed\n\n"
        + _md(dec[["seed", "events_found_by_C_not_B", "distinct_flights_with_extra_finds",
                   "C_to_B_test_burden_ratio", "ship_ml_ranker"]]))
    log(agg.to_string(index=False))
    return agg
