"""WindBorne ingest and the level-flight transfer behaviour, on synthetic observations."""

import json

import numpy as np
import pandas as pd
import pytest

from sqcr.detectors import Baseline, Robust
from sqcr.phases import LEVEL, label_phases
from sqcr.windborne import AIRBORNE_OFFSET_S, load_observations, to_flights


def _obs(mission, n, t0=1_700_000_000, alt0=15000.0, climb=0.0, temp=-55.0):
    rows = []
    for i in range(n):
        rows.append({"id": f"{mission}-{i}", "mission_id": f"{mission}-uuid", "mission_name": mission,
                     "timestamp": t0 + 10 * i, "altitude": alt0 + climb * 10 * i, "pressure": 120.0,
                     "temperature": temp, "humidity": 5.0, "speed_u": 10.0, "speed_v": 0.0,
                     "latitude": 37.0, "longitude": -122.0})
    return rows


def _write(tmp_path, rows, name="obs_0_1.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def test_load_dedups_and_splits_missions(tmp_path):
    a, b = _obs("W-1", 80), _obs("W-2", 80, alt0=200.0, climb=5.0)
    _write(tmp_path, a + b)
    _write(tmp_path, a[:10], "obs_1_2.jsonl")  # overlapping pages
    obs = load_observations(tmp_path)
    assert len(obs) == 160
    flights = {f.meta["mission_name"]: f for f in to_flights(obs)}
    assert set(flights) == {"W-1", "W-2"}
    # W-1 starts at 15 km, so its first minute is not a launch; W-2 starts near the ground
    assert flights["W-1"].data["time_s"].iat[0] == AIRBORNE_OFFSET_S
    assert flights["W-2"].data["time_s"].iat[0] == 0.0


def test_missing_ids_are_refused(tmp_path):
    rows = _obs("W-1", 60)
    for r in rows:
        r.pop("id")
    _write(tmp_path, rows)
    with pytest.raises(ValueError):
        load_observations(tmp_path)


def _held_run(climb_ms: float):
    """30 min at 10 s with a 0.25 C-quantised temperature; samples 90-150 (10 min) held constant."""
    from sqcr.ingest import _finish

    n = 180
    t = 10.0 * np.arange(n)
    z = 15000.0 + climb_ms * t
    rng = np.random.default_rng(0)
    temp = -55.0 - 0.0065 * (z - 15000.0) + np.cumsum(rng.normal(0, 0.15, n))
    temp[90:150] = temp[90]
    temp = np.round(temp / 0.25) * 0.25
    df = pd.DataFrame({"time_s": t + AIRBORNE_OFFSET_S, "height_m": z, "pressure_hpa": 120.0 * np.exp(-(z - 15000) / 7000),
                       "temp_c": temp, "rh_pct": 5.0})
    return _finish(df, "synthetic", f"held_{climb_ms}")


def _run_score(cands):
    hit = cands[(cands["kind"] == "stuck") & (cands["start"] <= 95) & (cands["end"] >= 145)]
    return float(hit["score"].max()) if len(hit) else 0.0


def test_held_value_is_judged_by_altitude_not_time():
    """Ten minutes of an unchanged temperature: normal while holding altitude, odd while climbing.

    The time-based repeat rule (A) cannot tell the two apart. B's stuck test asks how much
    the value should have changed over the altitude covered, so it scores the climbing case
    far higher. This is the behaviour the WindBorne transfer test turns on.
    """
    level, climb = _held_run(0.0), _held_run(3.0)
    assert (label_phases(level) == LEVEL).mean() > 0.9
    a_level, a_climb = _run_score(Baseline().candidates(level, "temp_c")), _run_score(Baseline().candidates(climb, "temp_c"))
    b_level, b_climb = _run_score(Robust().candidates(level, "temp_c")), _run_score(Robust().candidates(climb, "temp_c"))
    assert a_level > 0 and a_climb > 0 and a_level == pytest.approx(a_climb, rel=0.05)
    assert b_climb > 20 * b_level
