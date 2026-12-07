"""Synthetic sounding fixtures in ESC and NetCDF form.

They mimic the archive layout closely enough to exercise the readers
without committing any UCAR data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ESC_HEADER = """Data Type:                         UIUC Mobile Radiosonde/Ascending
Project ID:                        SNOWIE
Release Site Type/Site ID:         UIUC Mobile Site 1
Release Location (lon,lat,alt):    116 05.40'W, 44 18.60'N, -116.090, 44.310, 1500.0
UTC Release Time (y,m,d,h,m,s):    {y:04d}, {mo:02d}, {d:02d}, {h:02d}:{mi:02d}:00
Radiosonde Serial Number:          TEST{n}
/
/
/
/
/
Nominal Release Time (y,m,d,h,m,s):{y:04d}, {mo:02d}, {d:02d}, {h:02d}:00:00
 Time  Press  Temp  Dewpt  RH    Ucmp   Vcmp   spd   dir   Wcmp     Lon     Lat   Ele   Azi    Alt    Qp   Qt   Qrh  Qu   Qv   QdZ
  sec    mb     C     C     %     m/s    m/s   m/s   deg   m/s      deg     deg   deg   deg     m    code code code code code code
------ ------ ----- ----- ----- ------ ------ ----- ----- ----- -------- ------- ----- ----- ------- ---- ---- ---- ---- ---- ----
"""


def synth_profile(n: int = 600, dt: float = 1.0, seed: int = 0, inversion: bool = False):
    """A smooth ascent: 5 m/s, lapse rate 6.5 K/km, RH drying with height."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    z = 1500.0 + 5.0 * t
    p = 850.0 * np.exp(-(z - 1500.0) / 8000.0)
    temp = 5.0 - 0.0065 * (z - 1500.0) + rng.normal(0, 0.03, n)
    if inversion:  # +3 K warm layer between 2.5 and 2.8 km, smooth edges
        temp += 3.0 * np.clip((z - 2500.0) / 300.0, 0, 1) * (z < 3200)
    rh = np.clip(80.0 - 0.01 * (z - 1500.0) + rng.normal(0, 0.3, n), 1, 100)
    return t, z, p, temp, rh


def esc_rows(t, z, p, temp, rh, missing_temp_at=(), rh_round=None) -> list[str]:
    rows = []
    for i in range(len(t)):
        tc = 999.0 if i in missing_temp_at else temp[i]
        qt = 9.0 if i in missing_temp_at else 1.0
        r = round(rh[i] / rh_round) * rh_round if rh_round else rh[i]
        rows.append(
            f"{t[i]:6.1f} {p[i]:6.1f} {tc:5.1f} {999.0:5.1f} {r:5.1f} {2.0:6.1f} {1.0:6.1f} "
            f"{2.2:5.1f} {243.0:5.1f} {99.0:5.1f} {-116.09:8.3f} {44.31:7.3f} {999.0:5.1f} "
            f"{999.0:5.1f} {z[i]:7.1f} {1.0:4.1f} {qt:4.1f} {1.0:4.1f} {1.0:4.1f} {1.0:4.1f} {99.0:4.1f}"
        )
    return rows


def write_esc(path: Path, soundings: list[dict]) -> Path:
    parts = []
    for n, s in enumerate(soundings):
        parts.append(ESC_HEADER.format(n=n, **s["when"]) + "\n".join(s["rows"]))
    path.write_text("\n".join(parts) + "\n")
    return path


@pytest.fixture
def esc_two_soundings(tmp_path: Path) -> Path:
    t, z, p, temp, rh = synth_profile(300)
    gap_mask = np.ones(300, bool)
    gap_mask[150:180] = False  # 30 s telemetry gap in the second sounding
    s1 = {"when": dict(y=2017, mo=1, d=8, h=15, mi=2), "rows": esc_rows(t, z, p, temp, rh, missing_temp_at={10, 11})}
    s2 = {
        "when": dict(y=2017, mo=1, d=9, h=3, mi=5),
        "rows": esc_rows(t[gap_mask], z[gap_mask], p[gap_mask], temp[gap_mask], rh[gap_mask], rh_round=1.0),
    }
    return write_esc(tmp_path / "snowie_test.cls", [s1, s2])


@pytest.fixture
def netcdf_sounding(tmp_path: Path) -> Path:
    import xarray as xr

    t, z, p, temp, rh = synth_profile(200)
    temp_k = temp + 273.15
    temp_k[5] = -999.0
    ds = xr.Dataset(
        {
            "alt": ("time", z, {"units": "m"}),
            "pres": ("time", p * 100.0, {"units": "Pa"}),
            "tdry": ("time", temp_k, {"units": "K", "missing_value": -999.0}),
            "rh": ("time", rh, {"units": "%"}),
        },
        coords={"time": ("time", t, {"units": "seconds since launch"})},
        attrs={"launch_time": "2017-02-01T12:00:00"},
    )
    out = tmp_path / "sounding.nc"
    ds.to_netcdf(out)
    return out


def make_flight(seed: int = 0, n: int = 400, inversion: bool = False, gap: tuple[int, int] | None = None,
                fid: str | None = None):
    """Canonical flight DataFrame (as ingest produces) for detector tests."""
    import pandas as pd

    from sqcr.ingest import _finish

    t, z, p, temp, rh = synth_profile(n, dt=10.0, seed=seed, inversion=inversion)
    z = 800.0 + 4.5 * t
    rng = np.random.default_rng(seed + 100)
    rh = np.clip(70 + 10 * np.sin(t / 900.0) + rng.normal(0, 0.8, n), 1, 99)
    df = pd.DataFrame({"time_s": t, "height_m": z, "pressure_hpa": 920 * np.exp(-(z - 800) / 8000),
                       "temp_c": np.round(temp, 1), "rh_pct": np.round(rh, 1)})
    if gap:
        df = df.drop(index=range(*gap)).reset_index(drop=True)
    return _finish(df, "synthetic.cls", fid or f"synth{seed}")


@pytest.fixture
def flights():
    return [make_flight(s) for s in range(6)]
