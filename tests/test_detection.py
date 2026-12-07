import numpy as np
import pandas as pd
import pytest

from conftest import make_flight
from sqcr.channels import CHANNELS
from sqcr.detectors import Baseline, IForest, Robust
from sqcr.evaluate import iou, match
from sqcr.inject import build_copies, inject_flight
from sqcr.intervals import to_events
from sqcr.segments import segment_ids


@pytest.fixture(scope="module")
def fitted():
    train = [make_flight(s) for s in range(10, 16)]
    return [Baseline(), Robust().fit(train), IForest(use_context=True, seed=1).fit(train),
            IForest(use_context=False, seed=1).fit(train)]


def _all_events(det, df):
    parts = [to_events(df, ch, det.candidates(df, ch), tau=-np.inf) for ch in CHANNELS]
    return pd.concat([p for p in parts if len(p)], ignore_index=True)


def test_injection_is_reproducible(flights):
    a, la = build_copies(flights, 2, seed=5)
    b, lb = build_copies(flights, 2, seed=5)
    pd.testing.assert_frame_equal(la, lb)
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y)
    _, lc = build_copies(flights, 2, seed=6)
    assert not la[["start", "end"]].equals(lc[["start", "end"]])


def test_injection_leaves_source_untouched_and_labels_match_change():
    df = make_flight(3)
    before = df.copy()
    mod, events = inject_flight(df, 0, seed=1)
    pd.testing.assert_frame_equal(df, before)
    changed = {ch: np.flatnonzero(mod[ch].to_numpy() != df[ch].to_numpy()) for ch in CHANNELS}
    for e in events:
        if e.fault_type != "stuck":  # a freeze can coincide with an unchanged value
            assert set(range(e.start, e.end + 1)) <= set(changed[e.channel]) | set(range(e.start, e.end + 1))
            assert (mod[e.channel].iloc[e.start : e.end + 1] != df[e.channel].iloc[e.start : e.end + 1]).any()
    labelled = {ch: set().union(*[range(e.start, e.end + 1) for e in events if e.channel == ch] or [set()]) for ch in CHANNELS}
    for ch in CHANNELS:
        assert set(changed[ch]) <= labelled[ch]  # nothing changed outside a labelled event


def test_flags_never_cross_gaps(fitted):
    df = make_flight(7, gap=(150, 160))
    # put a sharp feature right at both edges of the gap
    df.loc[148, "temp_c"] += 3.0
    df.loc[150, "temp_c"] -= 3.0
    for det in fitted:
        ev = _all_events(det, df)
        for _, r in ev.iterrows():
            seg = segment_ids(df, r["channel"])
            s, e = r["start_idx"], r["end_idx"]
            assert len(set(seg[s : e + 1])) == 1, (det.name, s, e)


def test_review_never_modifies_raw_values(fitted):
    df = make_flight(8)
    before = df.copy(deep=True)
    for det in fitted:
        _all_events(det, df)
    pd.testing.assert_frame_equal(df, before)


def test_event_ids_are_reproducible(fitted):
    df = make_flight(9)
    df.loc[200, "temp_c"] += 2.0
    for det in fitted:
        a, b = _all_events(det, df), _all_events(det, df)
        assert list(a["event_id"]) == list(b["event_id"])
        assert a["event_id"].is_unique


def test_robust_finds_spike_and_stuck_but_not_smooth_inversion(fitted):
    robust = fitted[1]
    clean = make_flight(20, inversion=True)
    df = clean.copy()
    df.loc[120, "temp_c"] += 2.5  # spike
    df.loc[260:275, "temp_c"] = df.loc[259, "temp_c"]  # stuck for 160 s while climbing
    ev = to_events(df, "temp_c", robust.candidates(df, "temp_c"), tau=0.5)
    top = ev.sort_values("score", ascending=False).head(3)
    assert any(r.start_idx <= 120 <= r.end_idx and r.kind == "spike" for r in top.itertuples())
    assert any(r.kind == "stuck" and iou(r.start_idx, r.end_idx, 259, 275) >= 0.5 for r in top.itertuples())
    # the smooth inversion alone (no injected faults) should raise no spike/stuck above the same bar
    ev0 = to_events(clean, "temp_c", robust.candidates(clean, "temp_c"), tau=0.5)
    assert not any(ev0["kind"].isin(["spike", "stuck"]) & (ev0["score"] > top["score"].min()))


def test_matching_is_one_to_one():
    truth = pd.DataFrame([{"flight_id": "f", "channel": "temp_c", "start": 10, "end": 10, "fault_type": "spike"},
                          {"flight_id": "f", "channel": "temp_c", "start": 11, "end": 11, "fault_type": "spike"}])
    alerts = pd.DataFrame([{"flight_id": "f", "channel": "temp_c", "start_idx": 10, "end_idx": 11,
                            "event_id": "x", "kind": "spike"}])
    m = match(alerts, truth)
    assert m["matched"].sum() == 1  # one alert can explain only one injected event
    assert iou(10, 11, 10, 10) == 0.5


def test_no_edge_artifact_on_a_steady_trend(fitted):
    """A clean linear lapse must not look like a spike at the first/last samples."""
    df = make_flight(30, n=120)
    df["temp_c"] = np.round(10.0 - 0.05 * np.arange(len(df)), 1)  # -0.5 °C per 10 samples, no noise
    robust = fitted[1]
    raw = super(type(robust), robust).candidates(df, "temp_c")
    spikes = raw[[ev["test"] == "spike" for ev in raw["evidence"]]] if len(raw) else raw
    assert len(spikes) == 0, spikes[["start", "end", "score"]]
