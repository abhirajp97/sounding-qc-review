"""Download WindBorne observations and turn them into canonical flights.

The API key is read from the environment variable ``WINDBORNE_API_KEY`` or
from a local, gitignored ``.env`` file. It is never written anywhere else,
never logged, and never included in output files.

Downloaded observations stay in ``data/windborne/`` (gitignored): WindBorne's
data is not ours to redistribute. Only aggregate results are committed.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .ingest import Flight, _finish

API = "https://api.windbornesystems.com"
OBS_PATH = "/atlas/observations/v1/observations"


def api_key(env_file: Path = Path(".env")) -> str:
    key = os.environ.get("WINDBORNE_API_KEY")
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.strip().startswith("WINDBORNE_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        raise RuntimeError("Set WINDBORNE_API_KEY or put it in a gitignored .env file.")
    return key


def download(start: int, end: int, out_dir: Path, pause_s: float = 1.0, log=print) -> Path:
    """Fetch every observation measured in [start, end) (Unix seconds) to one JSONL file."""
    import urllib.request

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"obs_{start}_{end}.jsonl"
    headers = {"Authorization": f"Bearer {api_key()}", "Accept": "application/json",
               "User-Agent": "sounding-qc-review/0.1"}
    url = (f"{API}{OBS_PATH}?min_time={start}&max_time={end}"
           "&include_ids=true&include_mission_name=true")
    n, pages = 0, 0
    with out.open("w") as fh:
        while url:
            req = urllib.request.Request(url, headers=headers)
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        page = json.load(r)
                    break
                except Exception as exc:  # back off on rate limits / transient errors
                    wait = pause_s * 2 ** (attempt + 2)
                    log(f"  retry in {wait:.0f}s ({type(exc).__name__})")
                    time.sleep(wait)
            else:
                raise RuntimeError("giving up after repeated errors")
            for o in page.get("observations", []):
                fh.write(json.dumps(o) + "\n")
                n += 1
            pages += 1
            # Build the next request ourselves from next_since: the API's own
            # next_page link drops include_ids / include_mission_name.
            url = (f"{API}{OBS_PATH}?since={page['next_since']}&min_time={start}&max_time={end}"
                   "&include_ids=true&include_mission_name=true") if page.get("has_next_page") else None
            if pages % 20 == 0:
                log(f"  {pages} pages, {n} observations")
            time.sleep(pause_s)
    log(f"{out.name}: {n} observations in {pages} pages")
    return out


def load_observations(folder: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(folder.glob("obs_*.jsonl")):
        with p.open() as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if "id" not in df or df["id"].isna().any():
        raise ValueError("observations without ids: paging dropped include_ids")
    df = df.drop_duplicates("id").sort_values(["mission_id", "timestamp", "id"]).reset_index(drop=True)
    return df


AIRBORNE_M = 1000.0  # a record that starts above this was already flying
AIRBORNE_OFFSET_S = 3600.0


def to_flights(obs: pd.DataFrame, min_samples: int = 50) -> list[Flight]:
    """One Flight per mission: canonical columns, time since first observation.

    The API window usually opens mid-flight. A record whose first sample is
    already above ``AIRBORNE_M`` gets ``AIRBORNE_OFFSET_S`` added to its clock
    so detectors do not treat its first minute as the launch transient.
    """
    flights = []
    for mid, g in obs.groupby("mission_id"):
        g = g.sort_values(["timestamp", "id"])
        if len(g) < min_samples:
            continue
        t0 = float(g["timestamp"].iloc[0])
        airborne = float(g["altitude"].iloc[0]) > AIRBORNE_M
        df = pd.DataFrame({
            "time_s": g["timestamp"].to_numpy(float) - t0 + (AIRBORNE_OFFSET_S if airborne else 0.0),
            "height_m": g["altitude"].to_numpy(float),
            "pressure_hpa": g["pressure"].to_numpy(float),
            "temp_c": g["temperature"].to_numpy(float),
            "rh_pct": g["humidity"].to_numpy(float),
            "u_ms": g["speed_u"].to_numpy(float),
            "v_ms": g["speed_v"].to_numpy(float),
            "lat": g["latitude"].to_numpy(float),
            "lon": g["longitude"].to_numpy(float),
            "obs_id": g["id"].to_numpy(),
        })
        name = str(g["mission_name"].iloc[0]) if "mission_name" in g else str(mid)[:8]
        fid = f"{name}_{str(mid)[:6]}"
        meta = {"flight_id": fid, "source_file": "windborne_api", "format": "WindBorne API",
                "mission_id": mid, "mission_name": name,
                "release_utc": pd.to_datetime(t0, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%S"),
                "site": "WindBorne", "airborne_at_start": airborne}
        flights.append(Flight(_finish(df, "windborne_api", fid), meta))
    return flights
