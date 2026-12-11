# sounding-qc-review

An offline Python tool that helps a reviewer decide **which parts of a weather balloon flight deserve a second look**. It ranks suspicious stretches of the temperature and humidity readings, plots the measurements around each one, and explains why it was flagged. Every original observation stays available and unmodified.

Built on conventional radiosondes, then run **unchanged** on long-duration WindBorne balloons. The transfer test is the headline: it shows which assumptions in a QC rule are really assumptions about *how the balloon flies* and *how the instrument reports*.

**▶ [Example flight report](https://abhirajp97.github.io/sounding-qc-review/reports/201701312230_d4ff29.html)** (opens in the browser; [all examples](https://abhirajp97.github.io/sounding-qc-review/), also in [docs/](docs/) as standalone HTML that works offline).

---

## Does a radiosonde QC tool survive a balloon that holds altitude?

The detectors were frozen on 34 SNOWIE radiosondes, which climb from launch to burst in about an hour. They were then run on **three days of WindBorne observations** (5–7 December 2026 UTC): **53 missions and 1,588 flight-hours, 94 % of them in level flight**. Nothing was refit on WindBorne data.

![Alerts per channel-hour by flight phase](results/windborne/rates_by_phase.png)

| Alerts per channel-hour | SNOWIE ascent | WindBorne ascent | WindBorne descent | WindBorne level |
|---|---|---|---|---|
| A. fixed thresholds | 0.90 | 0.90 | 1.65 | 4.06 |
| B. robust | 0.89 | 3.69 | 3.87 | 2.20 |
| **B + measured reporting step** | – | **1.67** | **1.39** | **0.68** |
| ↳ humidity channel only | 0.90 (B) | 3.32 | 2.83 | 2.12 |
| ↳ temperature channel only | 0.87 (B) | 0.14 | 0.03 | 0.01 |
| *channel-hours observed* | *58* | *57* | *74* | *1580* |

What happened, in order:

1. **The fixed-threshold baseline (A) floods level flight.** Its stuck rule is "the value did not change for 60 s". On a radiosonde that is rare. On a balloon holding altitude it is normal: in one case the temperature at 17 km stayed within a single 0.28 °C reporting step for 54 minutes while the altitude stayed within ±20 m. The sensor was clearly alive, because it flickered one step and came back. 99% of A's level-flight alerts are `stuck`.
2. **The robust detector (B) does not make that mistake, but fails in a different way.** Its stuck test asks how much the reading *should* have changed over the altitude covered, so holding altitude is not evidence ([test](tests/test_windborne.py)). Its spike test, however, scales residuals by the typical sample-to-sample change. WindBorne repeats the previous value in **69 % of temperature samples** (SNOWIE: 7 %). The typical change is therefore zero, the scale falls to its 0.1 floor, and one or two ordinary 0.28 °C reporting steps score around 8 robust SDs (median of B's level-flight temperature alerts), well past the alert threshold.
3. **Telling B the instrument's reporting step fixes temperature, but not humidity.** The step is the typical size of a non-zero change, measured per flight from the data alone, with no labels and no refitting. Temperature alerts almost vanish: **11 in about 1,140 temperature channel-hours**. Humidity is what remains: 1,267 of the 1,279 alerts. Per humidity-hour that is **2.1 in level flight and 2.8–3.3 in ascent and descent, against 0.9 on SNOWIE**. The pooled 0.68 in the table is below the SNOWIE reference only because quiet temperature hours outnumber humidity hours two to one, so humidity is still an open problem, not a solved one. The remaining humidity alerts are mostly in mid-range RH, labelled `review` (a step that never comes back) or `spike`, and concentrated on a few missions (the top three carry 43 %). Humidity has a second quirk: **20 % of WindBorne RH samples read exactly 0.0 %** (SNOWIE: 0 %), which suggests the reported value bottoms out in very dry air.

**One alert, worked through.** A balloon descends through about 14.8 km. RH decays smoothly to exactly 0.0 % and sits there for 8 minutes. It then reads 1.2 %, three samples are missing (30 s), and it reappears at 4.1 % before decaying back to zero within about 80 s, with a smaller second bump, and later rising smoothly again lower down. The temperature warms steadily through the event and peaks about two minutes later near 14.5 km, then cools by 1.6 °C over the next 150 m of descent, so the bump sits just above a sharp temperature inversion. B labels it an `excursion` (it leaves and returns), and A only sees the flat zero stretches on either side as `stuck`. A thin moist layer above an inversion is physically plausible. So is a sensor transient, since a fast rise with an exponential decay is a classic response shape, and the missing samples arrive at the same moment. And because the readings sit at exactly 0.0 % on either side, how dry the air really was is unknown. That is a *review* call, and it is the kind of call the report is built to support.

**Caveats.** These are live observations from WindBorne's data API, not the MST-2 campaign file, which the API key does not reach. WindBorne already quality-controls them, so an alert means "worth inspecting", not "sensor failure". With no labels, these rates measure review burden, not accuracy. The observations stay out of this repository; only aggregates are committed ([results/windborne](results/windborne/README.md)).

---

## The radiosonde benchmark

Three detectors were compared on faults injected into held-out SNOWIE flights. Thresholds were chosen on validation flights at **2 alerts per unmodified flight** and frozen before test. The whole protocol (day split, injections, fit, calibrate, freeze, test) was repeated on **8 independent seeds**:

| Method | Injected faults found (test, mean and range) | Alerts per unmodified test flight |
|---|---|---|
| A. Fixed thresholds (baseline) | 37 % (27–46 %) | 1.9 |
| **B. Robust median/MAD, rarity-calibrated** | **41 % (34–47 %)** | **1.5** |
| C. Isolation Forest | 12 % (7–16 %) | 1.3 |
| C without height, pressure or other-channel features | 22 % (16–28 %) | 1.6 |

![Recall against review burden](results/benchmark/tradeoff.png)

- **B is the default, but on radiosondes it earns its place narrowly.** It ties A on spikes (24 vs 25 %) and stuck readings (81 vs 80 %). Its gain is temporary offsets (13 vs 2 %), which a rate rule cannot see because it only notices the two edges. The transfer test is where B's design actually pays off.
- **B's recall levels off near 50 % however many alerts it is allowed** (curve above; A tops out near 41 %, C near 14 %). The missed half are subtle faults, smaller than about 3× the local sample-to-sample variability. B finds 0 of 28 subtle spikes and offsets but 83 % of obvious spikes.
- **The ML challenger is not shipped.** The rule set in advance was to ship C only if it finds extra events on at least 3 flights at no more than 1.25× B's review burden. It failed on every seed ([per seed](results/benchmark/seeds/README.md)). Adding context features made it *worse*: on all-ascent radiosondes, height and pressure rates mostly encode ascent-rate wobble.
- **Launch transients dominate real alerts.** 21 of the 52 shortlisted alerts across all 34 flights start in the first 30 s, so B and C judge rarity separately for the first minute.

[Full results](results/benchmark/results.md), including recall by type and severity and near misses.

## Real radiosonde observations

[Four annotated examples](results/examples/README.md): a launch transient (a plausible fault); a cloud-top inversion that the rule mislabels as an `excursion`; an 8.5 °C jump across 110 m in a valley cold pool that the archive calls bad and that is physically defensible (the hardest event); and the dataset's one documented sensor problem (wet-bulbing near 540 hPa). That last one is **missed**, because it is a slow, self-recovering bias and every supported fault shape is abrupt.

Against the archive's own QC flags ([details](results/archive_flags/README.md)), 8 % of temperature alerts and 22 % of RH alerts overlap an archive flag. The archive's T/RH flags mostly track the balloon's *motion* (pressure and ascent-rate problems), which these detectors deliberately ignore. Neither side is ground truth.

## How it works

| | Spikes | Stuck readings | Temporary level shifts |
|---|---|---|---|
| **A. Baseline** | change between samples above a fixed rate per channel | identical values for longer than a fixed time | (not detected) |
| **B. Robust** | distance from the median of nearby samples, scaled by the median absolute deviation of nearby changes, floored at the reporting step | how much the reading *should* have changed given the altitude covered and the local vertical gradient | pair an abrupt jump with an opposite one 3–30 samples later; compare levels before, during and after |
| **C. Isolation Forest** | per-sample windows scored by a model fit on unmodified training flights: residual, variability, run length, jump, plus height and pressure rate and the other channel's residual and jump | (same model) | (same model) |

- **Ranking.** B and C rank alerts by **rarity**: −log10 of how many candidates per unmodified training flight score at least this high, judged per channel, test and launch/flight regime.
- **Labels.** `spike`, `excursion`, `stuck`, `shift`, `review` (a real layer is plausible: the reading doesn't return, a jump coincides with one in the other channel, or RH is pinned at 0/100 %), and `unclassified` (ML only).
- **Phase.** Every alert carries a flight phase (ascent / descent / level) from the 60 s smoothed vertical speed.

**Engineering.**

- Flags never cross a time gap, and reviewing never modifies raw values.
- Event IDs are stable across runs.
- Injections reproduce exactly, and the benchmark reproduces byte-for-byte.

All of these are covered by [tests](tests/).

**Out of scope, deliberately:** automatic repair, real-time alerting, and gradual calibration drift. On a single profile, drift and a real gradient can be indistinguishable.

## Quick start

```bash
uv sync
uv run pytest                                   # synthetic data only
```

**Radiosondes.** The data is *SNOWIE: UIUC Mobile Radiosonde Data, v1.0* (34 soundings, Jan–Mar 2017, Idaho; ESC ASCII, 10 s, NCAR/EOL QC flags), covered by the [UCAR terms of use](https://www.ucar.edu/terms-of-use) and not included here. Order it free from the [EOL archive](https://data.eol.ucar.edu/dataset/534.026) and unpack it into `data/snowie/`, then:

```bash
uv run sqcr audit data/snowie                   # inventory + aligned plot
uv run sqcr benchmark --extra-seeds 1,2,3,4,5,6,7,8   # rewrites results/benchmark and configs/
uv run sqcr review data/snowie                  # per-flight CSV + standalone HTML report
uv run sqcr compare-flags                       # results/archive_flags/
```

**WindBorne transfer test.** You need a WindBorne API key. Put it in a file named `.env` in the repo root (gitignored; never commit it):

```
WINDBORNE_API_KEY=<your key>
```

```bash
uv run sqcr windborne-download --hours 72       # data/windborne/raw/ (gitignored)
uv run sqcr transfer                            # results/windborne/ (aggregates only)
uv run python scripts/windborne_walkthrough.py  # local figures in out/ (not committed)
```

Citation: UIUC (2017). *SNOWIE: UIUC Mobile Radiosonde Data. Version 1.0.* UCAR/NCAR – Earth Observing Laboratory. https://doi.org/10.5065/D6MS3RHD

## Next

- **Descent.** WindBorne descents are where both instrument quirks and real layers show up together (the worked example above). A stuck test that also uses the other channel's behaviour during descent is the next thing to try.
- **The remaining humidity alerts.** Is a step that never comes back a layer boundary or a sensor offset? On a balloon that holds altitude, the balloon itself can check: it often recrosses the same air minutes later. Comparing readings on repeat crossings of the same level is the natural next test.
- **RH clipped at 0 %.** Separating "dry air below the sensor's floor" from "humidity channel not reporting" needs to know whether the instrument can report values below zero.
- **CHEESEHEAD** (NCAR/EOL ISS radiosondes, EOL 592.001), as an external radiosonde check without retuning.
