import numpy as np
from typer.testing import CliRunner

from sqcr.audit import inventory
from sqcr.cli import app
from sqcr.ingest import CANONICAL, load_flights, read_esc, read_netcdf
from sqcr.segments import segment_ids


def test_esc_splits_soundings_and_keeps_provenance(esc_two_soundings):
    flights = read_esc(esc_two_soundings)
    assert len(flights) == 2
    a, b = flights
    assert a.flight_id != b.flight_id
    assert a.meta["release_utc"] == "2017-01-08T15:02:00"
    assert list(a.data.columns[: len(CANONICAL)]) == CANONICAL
    assert (a.data["orig_idx"].to_numpy() == np.arange(len(a.data))).all()
    assert (a.data["source_file"] == "snowie_test.cls").all()


def test_esc_missing_codes_become_nan(esc_two_soundings):
    a = read_esc(esc_two_soundings)[0].data
    assert a["temp_c"].iloc[[10, 11]].isna().all()
    assert a["q_t"].iloc[[10, 11]].isna().all()  # flag 9 = missing
    assert a["temp_c"].notna().sum() == len(a) - 2


def test_flight_ids_are_stable(esc_two_soundings):
    ids1 = [f.flight_id for f in read_esc(esc_two_soundings)]
    ids2 = [f.flight_id for f in read_esc(esc_two_soundings)]
    assert ids1 == ids2


def test_netcdf_units_and_fill(netcdf_sounding):
    (f,) = read_netcdf(netcdf_sounding)
    d = f.data
    assert np.isnan(d["temp_c"].iat[5])
    assert 0 < d["temp_c"].iat[0] < 10  # Kelvin converted to °C
    assert 800 < d["pressure_hpa"].iat[0] < 900  # Pa converted to hPa


def test_gap_starts_new_segment(esc_two_soundings):
    b = read_esc(esc_two_soundings)[1].data
    seg = segment_ids(b, "temp_c")
    assert seg.max() == 1  # one 30 s gap -> two segments
    gap_at = int(np.flatnonzero(np.diff(seg))[0])
    assert b["time_s"].iat[gap_at + 1] - b["time_s"].iat[gap_at] > 10


def test_audit_inventory(esc_two_soundings):
    inv = inventory(load_flights(esc_two_soundings.parent))
    assert len(inv) == 2
    assert inv.loc[1, "n_gaps"] == 1
    assert inv.loc[0, "cadence_s"] == 1.0


def test_cli_audit_writes_inventory_and_plot(esc_two_soundings, tmp_path):
    out = tmp_path / "audit"
    res = CliRunner().invoke(app, ["audit", str(esc_two_soundings), "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert (out / "inventory.csv").exists()
    assert len(list(out.glob("*.png"))) == 1
