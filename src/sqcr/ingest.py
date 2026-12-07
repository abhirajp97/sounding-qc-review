"""Read sounding files into one canonical table.

Every flight becomes a DataFrame with these columns:

    flight_id, source_file, orig_idx, time_s, height_m, pressure_hpa,
    temp_c, rh_pct, u_ms, v_ms, wspd_ms, wdir_deg,
    q_p, q_t, q_rh  (archive QC flags, NaN when the source has none)

Raw values are never modified apart from mapping missing-value codes to NaN.
``orig_idx`` is the row position of the sample inside its sounding in the
source file, so any flag can be traced back to the original observation.

Two source formats are supported:

* EOL Sounding Composite (ESC) ASCII, the format the EOL archive lists for
  SNOWIE 534.026. One file may hold several soundings.
* NetCDF (as converted by EOL or similar). Variables are found by name,
  ``standard_name`` or units, so small naming differences are tolerated.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL = [
    "flight_id", "source_file", "orig_idx", "time_s", "height_m", "pressure_hpa",
    "temp_c", "rh_pct", "u_ms", "v_ms", "wspd_ms", "wdir_deg", "q_p", "q_t", "q_rh",
]

# ESC column order (21 columns) and missing-value codes, per the EOL ESC readme.
# w_ms is the ascent rate.
ESC_COLUMNS = [
    "time_s", "pressure_hpa", "temp_c", "dewpt_c", "rh_pct", "u_ms", "v_ms",
    "wspd_ms", "wdir_deg", "w_ms", "lon", "lat", "elev_deg", "range_m", "height_m",
    "q_p", "q_t", "q_rh", "q_u", "q_v", "q_dz",
]
ESC_MISSING = {
    "time_s": 9999.0, "pressure_hpa": 9999.0, "temp_c": 999.0, "dewpt_c": 999.0,
    "rh_pct": 999.0, "u_ms": 9999.0, "v_ms": 9999.0, "wspd_ms": 999.0,
    "wdir_deg": 999.0, "w_ms": 999.0, "lon": 9999.0, "lat": 999.0,
    "elev_deg": 999.0, "range_m": 999.0, "height_m": 99999.0,
}
# ESC QC flags: 1 good, 2 questionable, 3 bad, 4 estimated, 9 missing, 99 unchecked.
ESC_FLAG_MISSING = 9.0


@dataclass
class Flight:
    """One sounding plus its header metadata."""

    data: pd.DataFrame
    meta: dict = field(default_factory=dict)

    @property
    def flight_id(self) -> str:
        return str(self.data["flight_id"].iat[0]) if len(self.data) else self.meta.get("flight_id", "")


def _flight_id(source: str, release: str | None, ordinal: int) -> str:
    """Stable, human-readable ID: release time if known, plus a short hash."""
    key = f"{Path(source).name}|{release}|{ordinal}"
    short = hashlib.sha1(key.encode()).hexdigest()[:6]
    if release:
        stamp = re.sub(r"[^0-9]", "", release)[:12]
        return f"{stamp}_{short}"
    return f"{Path(source).stem}_{ordinal}_{short}"


def _finish(df: pd.DataFrame, source: str, fid: str) -> pd.DataFrame:
    df = df.copy()
    df["flight_id"] = fid
    df["source_file"] = Path(source).name
    df["orig_idx"] = np.arange(len(df), dtype=np.int64)
    for col in CANONICAL:
        if col not in df:
            df[col] = np.nan
    return df[CANONICAL + [c for c in df.columns if c not in CANONICAL]]


# --------------------------------------------------------------------------- ESC

def _parse_esc_header(lines: list[str]) -> dict:
    meta: dict = {}
    for line in lines:
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        key, val = key.strip(), val.strip()
        if key.startswith("UTC Release Time"):
            nums = re.findall(r"\d+", val)
            if len(nums) >= 6:
                y, mo, d, h, mi, s = (int(n) for n in nums[:6])
                meta["release_utc"] = f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}"
        elif key.startswith("Release Site Type/Site ID"):
            meta["site"] = val
        elif key.startswith("Release Location"):
            meta["release_location"] = val
        elif key.startswith("Data Type"):
            meta["data_type"] = val
        elif key.startswith("Project ID"):
            meta["project"] = val
        elif key.startswith("Radiosonde Serial Number") or key.startswith("Sonde"):
            meta.setdefault("sonde", val)
    return meta


def read_esc(path: str | Path) -> list[Flight]:
    """Read every sounding in an ESC file."""
    path = Path(path)
    text = path.read_text(errors="replace").splitlines()
    starts = [i for i, ln in enumerate(text) if ln.startswith("Data Type:")]
    if not starts:
        raise ValueError(f"{path.name}: no 'Data Type:' header, not an ESC file")
    starts.append(len(text))

    flights = []
    for ordinal, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        block = text[a:b]
        dash = next((i for i, ln in enumerate(block) if ln.strip().startswith("------")), None)
        if dash is None:
            continue
        meta = _parse_esc_header(block[:dash])
        rows = []
        for ln in block[dash + 1:]:
            parts = ln.split()
            if len(parts) < len(ESC_COLUMNS):
                continue
            try:
                rows.append([float(x) for x in parts[: len(ESC_COLUMNS)]])
            except ValueError:
                continue
        df = pd.DataFrame(rows, columns=ESC_COLUMNS)
        for col, code in ESC_MISSING.items():
            df.loc[np.isclose(df[col], code), col] = np.nan
        for q in ("q_p", "q_t", "q_rh", "q_u", "q_v", "q_dz"):
            df.loc[df[q] == ESC_FLAG_MISSING, q] = np.nan
        fid = _flight_id(str(path), meta.get("release_utc"), ordinal)
        meta.update(flight_id=fid, source_file=path.name, format="ESC", ordinal=ordinal)
        flights.append(Flight(_finish(df, str(path), fid), meta))
    return flights


# ------------------------------------------------------------------------ NetCDF

# Candidate names per canonical field, checked in order (case-insensitive).
_NC_NAMES = {
    "time_s": ["time_offset", "time_since_launch", "elapsed_time", "time", "tdry_time"],
    "height_m": ["alt", "altitude", "height", "geopotential_height", "gpht", "z"],
    "pressure_hpa": ["pres", "pressure", "press", "p"],
    "temp_c": ["tdry", "temp", "temperature", "air_temperature", "t"],
    "rh_pct": ["rh", "relative_humidity", "humidity"],
    "u_ms": ["u_wind", "u", "ucmp", "eastward_wind"],
    "v_ms": ["v_wind", "v", "vcmp", "northward_wind"],
    "wspd_ms": ["wspd", "wind_speed", "spd"],
    "wdir_deg": ["deg", "wdir", "wind_direction", "dir"],
    "q_p": ["qc_pres", "qp", "pres_qc"],
    "q_t": ["qc_tdry", "qt", "tdry_qc", "temp_qc"],
    "q_rh": ["qc_rh", "qrh", "rh_qc"],
}
_NC_STANDARD = {
    "height_m": ["altitude", "geopotential_height", "height"],
    "pressure_hpa": ["air_pressure"],
    "temp_c": ["air_temperature"],
    "rh_pct": ["relative_humidity"],
    "u_ms": ["eastward_wind"],
    "v_ms": ["northward_wind"],
    "wspd_ms": ["wind_speed"],
    "wdir_deg": ["wind_from_direction"],
}


def _find_var(ds, field_name: str):
    lower = {name.lower(): name for name in ds.variables}
    for cand in _NC_NAMES.get(field_name, []):
        if cand in lower:
            return ds[lower[cand]]
    for name, var in ds.variables.items():
        if var.attrs.get("standard_name") in _NC_STANDARD.get(field_name, []):
            return var
    return None


def _to_units(values: np.ndarray, units: str, field_name: str) -> np.ndarray:
    u = (units or "").strip().lower()
    if field_name == "temp_c" and u in {"k", "kelvin", "degk"}:
        return values - 273.15
    if field_name == "pressure_hpa" and u in {"pa", "pascal", "pascals"}:
        return values / 100.0
    if field_name == "pressure_hpa" and u == "kpa":
        return values * 10.0
    if field_name == "rh_pct" and u in {"1", "fraction", "0-1"}:
        return values * 100.0
    if field_name == "height_m" and u in {"km", "kilometers"}:
        return values * 1000.0
    return values


def read_netcdf(path: str | Path) -> list[Flight]:
    """Read a single-sounding NetCDF file."""
    import xarray as xr

    path = Path(path)
    with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as ds:
        cols: dict[str, np.ndarray] = {}
        missing = []
        for fname in _NC_NAMES:
            var = _find_var(ds, fname)
            if var is None:
                missing.append(fname)
                continue
            vals = np.array(var.values, dtype=float).ravel()  # copy: never touch the source
            for attr in ("missing_value", "_FillValue"):
                code = var.attrs.get(attr, var.encoding.get(attr))
                if code is not None:
                    vals[np.isclose(vals, float(np.ravel(code)[0]))] = np.nan
            cols[fname] = _to_units(vals, var.attrs.get("units", ""), fname)
        required = {"time_s", "height_m", "temp_c", "rh_pct"}
        if required & set(missing):
            raise ValueError(
                f"{path.name}: could not find {sorted(required & set(missing))}. "
                f"Variables present: {sorted(ds.variables)}"
            )
        n = max(len(v) for v in cols.values())
        cols = {k: v for k, v in cols.items() if len(v) == n}
        # time may be seconds since launch or since epoch; normalise to since-launch.
        t = cols["time_s"]
        if np.nanmin(t) > 1e6:
            cols["time_s"] = t - np.nanmin(t)
        meta = {k: str(v) for k, v in ds.attrs.items()}
        release = meta.get("launch_time") or meta.get("release_time") or meta.get("time_coverage_start")
    df = pd.DataFrame(cols)
    fid = _flight_id(str(path), release, 0)
    meta.update(flight_id=fid, source_file=path.name, format="NetCDF", ordinal=0, release_utc=release)
    return [Flight(_finish(df, str(path), fid), meta)]


# ----------------------------------------------------------------------- dispatch

NC_SUFFIXES = {".nc", ".cdf", ".nc4", ".netcdf"}


def read_any(path: str | Path) -> list[Flight]:
    path = Path(path)
    if path.suffix.lower() in NC_SUFFIXES:
        return read_netcdf(path)
    with path.open("rb") as fh:
        magic = fh.read(4)
    if magic[:3] == b"CDF" or magic == b"\x89HDF":
        return read_netcdf(path)
    return read_esc(path)


def discover(target: str | Path) -> list[Path]:
    target = Path(target)
    if target.is_file():
        return [target]
    files = [p for p in sorted(target.rglob("*")) if p.is_file() and not p.name.startswith(".")]
    keep = []
    for p in files:
        suffix = p.suffix.lower()
        if suffix in NC_SUFFIXES:
            keep.append(p)
        elif suffix in {".cls", ".esc", ".txt", ""}:
            with p.open("r", errors="replace") as fh:  # sniff: ESC starts with "Data Type:"
                if fh.readline().startswith("Data Type:"):
                    keep.append(p)
    return keep


def load_flights(target: str | Path) -> list[Flight]:
    flights: list[Flight] = []
    for p in discover(target):
        try:
            flights.extend(read_any(p))
        except ValueError as exc:  # not a sounding file; report and move on
            print(f"skip {p.name}: {exc}")
    return flights
