# sounding-qc-review

An offline Python tool that helps a reviewer decide **which parts of a weather balloon flight deserve a second look**. It ranks suspicious stretches of the temperature and humidity readings, plots the measurements around each one, and explains why it was flagged. Every original observation stays available and unmodified.

The decision it is built around: when a temperature jumps, did **one sample jump and come straight back** (a sensor fault), or did **the balloon climb into a different layer of air** (real atmosphere)? Telling those apart takes the timing, the altitude change and the neighbouring readings, so every alert shows all three.

**▶ Start here: [example flight report](docs/reports/201701312230_d4ff29.html)** (standalone HTML, works offline; [all examples](docs/index.html)).

---

## The hardest event to classify

![An 8.5 °C jump in 110 m at 1.3 km, with RH peaking just below it](results/examples/3_ambiguous.png)

On the evening of 31 January 2017 over Boise, the temperature rises **8.5 °C across about 110 m** at 1.3 km and stays warm, while humidity peaks just below the jump and falls away above it.

- **The archive's own QC marks the jump *bad*,** because a lapse rate of about 77 K/km breaks its automated limit.
- **My tool flags the humidity peak below it as `review`,** because it never returns to its earlier trend, so a step or a layer is plausible. It does *not* flag the temperature step: a jump that never comes back is not a spike, a stuck reading or a temporary shift.
- **Physically, both readings are defensible.** Late-January Boise is cold-pool season, and a saturated layer of trapped valley air under a sharp warm inversion looks exactly like this.

A single profile can't settle it. It would take a nearby surface station or another sounding from the same night, so the right output is *review*, not *fault*. [More in the annotated examples.](results/examples/README.md)

---

## Results

Three detectors were compared on injected faults at a common review budget of **2 alerts per unmodified flight**. Thresholds were chosen on validation flights and frozen before test. The whole protocol (day split, injections, fit, calibrate, freeze, test) was repeated on **8 independent seeds**:

| Method | Injected faults found (test, mean and range) | Alerts per unmodified test flight |
|---|---|---|
| A. Fixed thresholds (baseline) | 37 % (27–46 %) | 1.9 |
| **B. Robust median/MAD, rarity-calibrated** | **41 % (34–47 %)** | **1.5** |
| C. Isolation Forest | 12 % (7–16 %) | 1.3 |
| C without height, pressure or other-channel features | 22 % (16–28 %) | 1.6 |

By fault type, pooled over all seeds (3,576 injected faults):

| | Spikes | Stuck readings | Temporary offsets |
|---|---|---|---|
| A | 25 % | 80 % | 2 % |
| B | 24 % | 81 % | **13 %** |
| C | 16 % | 16 % | 2 % |

**What I conclude:**

- **B is the default, but it earns its place narrowly.** It ties the simple baseline on spikes and stuck readings. Its whole gain is temporary offsets, which A essentially cannot see because a fixed rate rule only notices the two edges. It also raises fewer alerts on clean flights.
- **The ML challenger is not shipped.** The rule set in advance was: ship C only if it finds extra events on at least 3 flights at no more than 1.25× B's review burden. It failed that on every seed. [Per-seed decisions.](results/benchmark/seeds/README.md)
- **Adding context made C worse, not better.** Removing height, pressure and the other channel almost doubled its recall. On SNOWIE every flight is a climb, so height and pressure rates mostly encode ascent-rate wobble. And the other channel's features made one event raise an alert on *both* channels until I required each alert's strongest evidence to come from its own channel.
- **Subtle faults are missed by every method.** These are faults smaller than about 3× the local sample-to-sample variability; recall for them is 0–5 % except for stuck readings. ([Breakdown by type and severity.](results/benchmark/results.md))
- **Launch transients dominate real alerts.** 21 of the 52 shortlisted alerts across all 34 flights start in the first 30 s, while the sensor is still settling. B and C therefore judge rarity separately for the first minute and the rest of the flight. Otherwise launch artefacts would crowd out everything else on the shortlist.

## Real observations

[Four annotated examples](results/examples/README.md) from the original flights:

1. **Plausible fault: a launch transient.** RH reads 38 % at release and 76 % ten seconds and 19 m later. The archive agrees it is questionable.
2. **Atmospheric feature: a cloud-top inversion** that the rule mislabels as a temperature `excursion`. The report's context (RH collapsing, normal lapse rate resuming from the new level) is what shows it is real air.
3. **Ambiguous: the inversion above.**
4. **Worked failure case: the dataset's one documented sensor problem** (wet-bulbing near 540 hPa) is **not flagged at all**. It is a slow, self-recovering cold bias, while all three supported fault shapes are abrupt.

**Agreement with the archive's QC flags** (all 34 flights, frozen model, no retuning; [details](results/archive_flags/README.md)):

- **8 % of temperature alerts and 22 % of RH alerts** overlap an archive questionable or bad flag.
- **The tool catches only 2 % (T) and 6 % (RH) of archive-flagged runs.** Every archive-flagged temperature run in this dataset comes with a pressure or ascent-rate flag. The archive's T and RH flags mostly describe the balloon's *motion*, which these detectors are deliberately not looking at.
- **The real overlap test is the 12 RH-only archive runs, and the tool catches none.** Neither side is ground truth.

## Evidence

**Engineering**

- **One command per job:**
  - `sqcr audit` inventories cadence, gaps, duplicates and coverage.
  - `sqcr review` writes a ranked CSV and a standalone HTML report per flight.
  - `sqcr benchmark` reproduces every number above.
  - `sqcr compare-flags` runs the archive comparison.
- **Provenance:** every alert carries `flight_id`, `source_file` and original sample indices, and the report shows the raw rows.
- **Tests** ([tests/](tests/)) check that:
  - flags never cross a time gap (a test caught a real bug where the forest could);
  - reviewing never modifies raw values;
  - event IDs repeat exactly across runs;
  - injections reproduce exactly;
  - a clean steady lapse rate raises no spike at the ends of a flight (another real bug the examples surfaced);
  - matching is one-to-one.
- **Reproducibility:** running the full benchmark twice produced 130 byte-identical output files. The split, seeds and frozen configuration are in [configs/](configs/).

**Data science**

- **Held-out flights.** Entire launch days were assigned to train, validation or test *before* any copies were made, so all versions of a flight stay in one split.
- **Baseline first.** Fixed thresholds were recorded first, and every added piece of complexity had to beat them at the same review budget.
- **Frozen before test.** Thresholds and parameters were written to `configs/frozen.yaml` before test flights were scored.
- **Honest caveat.** I iterated the detector design while looking at the first seed's results, including some of its test misses. That is why the headline numbers are averages over 8 *further* seeds, each with a new split and new injections.
- **Failure analysis** covers [near misses](results/benchmark/near_misses.csv), the [wet-bulbing miss](results/examples/README.md#4-worked-failure-case-the-documented-wet-bulbing-is-missed), the mislabelled cloud top, and the context ablation.

## How it works

| | Spikes | Stuck readings | Temporary level shifts |
|---|---|---|---|
| **A. Baseline** | change between samples above a fixed rate per channel | identical values for longer than a fixed time | (not detected) |
| **B. Robust** | distance from the median of nearby samples, scaled by the median absolute deviation of nearby changes, floored at reporting precision | how much the reading *should* have changed given the altitude climbed and the local vertical gradient | pair an abrupt jump with an opposite one 3–30 samples later; compare levels before, during and after |
| **C. Isolation Forest** | per-sample windows scored by a model fit on unmodified training flights: residual, variability, run length, jump, plus height and pressure rate and the other channel's residual and jump | (same model) | (same model) |

B and C rank alerts by **rarity**: −log10 of how many candidates per unmodified training flight score at least this high, judged separately per channel, test and launch/flight regime. One threshold then spends the review budget on the most surprising evidence, whichever test produced it.

Labels a reviewer sees: `spike`, `excursion`, `stuck`, `shift`, `review` (a real layer is plausible: it doesn't return, coincides with a jump in the other channel, or RH is pinned at 0/100 %), and `unclassified` (ML only).

**Out of scope, deliberately:** automatic repair, real-time alerts, and gradual calibration drift. On a single profile, drift and a real atmospheric gradient can be indistinguishable. The wet-bulbing miss is a concrete instance of that ambiguity.

## Quick start

The data is **SNOWIE: UIUC Mobile Radiosonde Data, v1.0**: 34 quality-controlled soundings from 8 January to 9 March 2017, Idaho. It comes as ESC ASCII at 10 s resolution with NCAR/EOL QC flags. The files are covered by the [UCAR terms of use](https://www.ucar.edu/terms-of-use) and are not included here.

1. Create a free account on the [EOL archive](https://data.eol.ucar.edu/dataset/534.026) and order the dataset (ESC or NetCDF both work).
2. Unpack it into `data/snowie/`.
3. Run:

```bash
uv sync
uv run pytest                                   # 15 tests, synthetic data only
uv run sqcr audit data/snowie                   # inventory + aligned plot
uv run sqcr benchmark --extra-seeds 1,2,3,4,5,6,7,8   # about 90 s; rewrites results/ and configs/
uv run sqcr review data/snowie                  # out/review/<flight>.html, <flight>_events.csv, index.html
uv run sqcr compare-flags                       # results/archive_flags/
uv run python scripts/make_examples.py          # results/examples/*.png
uv run python scripts/make_docs.py              # docs/ example reports
```

Citation: UIUC (2017). *SNOWIE: UIUC Mobile Radiosonde Data. Version 1.0.* UCAR/NCAR – Earth Observing Laboratory. https://doi.org/10.5065/D6MS3RHD

## Next

- **External check on CHEESEHEAD** (NCAR/EOL ISS radiosondes, EOL 592.001): compare the frozen tool with that archive's flags, without retuning.
- **Transfer test on WindBorne MST-2.** Conventional radiosondes only go up; WindBorne balloons ascend, descend and hold altitude for long periods. The question is whether a detector frozen on SNOWIE mistakes normal flight behaviour for a sensor fault. For example, a temperature that barely changes while the balloon holds altitude is not the same evidence as one that stays identical through a long descent. The stuck rule already scores by altitude traversed, and every alert carries a flight phase (ascent / descent / level). The unchanged detector will be run and alerts per flight-hour reported for each phase, with one alert worked through. MST-2 observations are already quality-controlled by WindBorne, so an alert there means "worth inspecting", not "sensor failure". Only aggregate results will be published here.
