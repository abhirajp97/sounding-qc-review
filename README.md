# sounding-qc-review

An offline tool that helps a reviewer decide which parts of a weather balloon flight deserve a second look. It flags suspicious stretches of the temperature and relative-humidity readings, ranks them, shows the surrounding measurements, and explains why each one was flagged. The original observations are never modified.

The central question is whether a temperature jump is a **sensor fault** (one sample jumps and immediately returns) or **real atmosphere** (the balloon warms steadily as it climbs through a layer). The tool is built around giving the reviewer the timing, altitude change and neighbouring readings needed to tell the two apart.

> Status: work in progress. See the roadmap below.

## Roadmap

1. Ingest and audit flights ✅ (all 34 SNOWIE soundings: 10 s cadence, no gaps, full T/RH coverage)
2. Reproducible benchmark with injected spikes, stuck readings and temporary offsets, split by launch day ✅
3. Three detectors compared at a fixed review budget: a threshold baseline, a robust median/MAD detector, and an Isolation Forest challenger ✅ ([results](results/benchmark/results.md), [across 9 splits](results/benchmark/seeds/README.md))
4. Validation on real observations, plus an external check against archive QC flags (CHEESEHEAD)
5. Packaged review command, per-flight HTML report, and reproducible results
6. **Transfer test on WindBorne MST-2.** Conventional radiosondes only go up; WindBorne balloons ascend, descend and hold altitude for long periods. The question is whether a detector frozen on SNOWIE mistakes normal flight behaviour for a sensor fault. For example, a temperature that barely changes while the balloon holds altitude is not the same evidence as one that stays identical through a long descent. The unchanged detector will be run and alerts per flight-hour reported separately for ascent, descent and level flight, with one alert worked through using the surrounding measurements. MST-2 observations are already quality-controlled by WindBorne, so an alert there means "worth inspecting", not "sensor failure". The observations will not be redistributed; only aggregate results (and attributed figures, where permitted) will appear here.

## Results so far (milestone 3)

At a budget of 2 alerts per unmodified flight, averaged over 8 independent day splits and injections:

| Method | Injected faults found (test) | Alerts per unmodified test flight |
|---|---|---|
| A: fixed thresholds | 37 % (27–46 %) | 1.9 |
| **B: robust median/MAD, rarity-calibrated** | **41 % (35–46 %)** | **1.6** |
| C: Isolation Forest | 14 % (7–21 %) | 1.4 |
| C without height/pressure/other-channel features | 22 % (16–28 %) | 1.7 |

- **B is the default.** The ML challenger never met the ship rule (extra finds on at least 3 flights at comparable burden) on any split.
- **Context hurt C.** On SNOWIE every flight is a climb, so height and pressure rates mostly encode ascent-rate wobble, and the other channel's features echo one event onto both channels.
- **B's main gain over A is temporary offsets.** A finds none, because its fixed-rate rule sees only the two edges.
- **Subtle faults are missed by every method.** These are faults smaller than about 3× the local sample-to-sample variability.
- **Launch transients dominate alerts on unmodified flights.** These are large changes in the first 30 s while the sensor settles. B and C therefore judge rarity separately for the first minute and the rest of the flight.

## Data

The data is the **SNOWIE: UIUC Mobile Radiosonde Data, Version 1.0**: 34 quality-controlled soundings released from 8 January to 9 March 2017 in the Payette Basin, Idaho.

- Dataset page: https://data.eol.ucar.edu/dataset/534.026
- Format: ESC ASCII, 10 s resolution, one file per day (21 files, 34 soundings), with NCAR/EOL QC flags per sample. The dataset readme notes one known sensor issue: wet-bulbing near 540 hPa on 2017-03-09 13:30 UTC.
- Citation: UIUC (2017). *SNOWIE: UIUC Mobile Radiosonde Data. Version 1.0.* UCAR/NCAR – Earth Observing Laboratory. https://doi.org/10.5065/D6MS3RHD

The raw files are covered by the [UCAR terms of use](https://www.ucar.edu/terms-of-use), so they are not included in this repo. To get them:

1. Sign in (free account) on the EOL data archive and open the dataset page above.
2. Order or download the data files. Either the default ESC ASCII format or NetCDF works.
3. Unpack them into `data/snowie/`.

## Quick start

```bash
uv sync
uv run sqcr audit data/snowie            # inventory of every flight + aligned plot of the first
uv run pytest
```

`sqcr audit` writes `out/audit/inventory.csv`. For each flight it records cadence, gaps, duplicate timestamps, time reversals, channel coverage and the share of archive QC flags. It also writes an aligned temperature / RH / height / pressure plot.

## Design notes

- **Provenance.** Every row keeps `flight_id`, `source_file` and `orig_idx` (its position in the source sounding), so any alert can be traced back to the original observation.
- **Gaps.** Flights are split into segments wherever the time step exceeds 5× the median cadence (minimum 10 s). Detectors work within segments, so no flag can cross a gap.
- **Formats.** One canonical table is produced from either ESC ASCII (several soundings per file supported) or NetCDF (variables found by name, `standard_name` or units, with K → °C and Pa → hPa conversion).
