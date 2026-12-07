# Annotated real-data examples (SNOWIE, original flights)

These are unmodified flights reviewed with the frozen model (`configs/model_B_robust.json`, no retuning). A filled marker is a sample the tool flagged; faded means it appears only in the full list, below the review threshold. An **x** marks a sample the archive itself flagged questionable or bad. Every verdict below is a reviewer's judgement from the surrounding measurements. None of them is ground truth.

Regenerate the figures with `uv run python scripts/make_examples.py`.

---

## 1. Plausible fault: the RH reading at release

![](1_plausible_fault.png)

**Flight** 201701080600 (2017-01-08 06:00 UTC, Boise). **Tool:** rank #1, RH `spike` at samples 0–1. *"38.0 vs neighbour median 77.9: 67 robust SDs."*

| Sample | t (s) | Height (m) | T (°C) | RH (%) | Archive QC |
|---|---|---|---|---|---|
| 0 | 0 | 820 | −2.5 | 38.0 | questionable |
| 1 | 10 | 839 | −5.4 | 76.4 | questionable |
| 2 | 20 | 879 | −5.9 | 81.6 | good |

**Reading.** RH doubles and temperature drops 2.9 °C within 19 m and 10 s, then both settle into a smooth profile. Air does not change that much over 19 m near the ground. The first sample most likely reflects a sensor that was still in equilibrium with the warmer, drier launch environment. The archive independently marks both samples questionable.

**Verdict: plausible sensor fault (launch transient).** 21 of the 52 alerts on the 34 original flights start in the first four samples, so this is the most common thing the tool finds. B and C therefore judge rarity separately for the first minute after release; otherwise launch transients would crowd out everything else on the shortlist.

---

## 2. Atmospheric feature: a cloud-top inversion that the rule mislabels

![](2_atmospheric_feature.png)

**Flight** 201703071730 (2017-03-07 17:30 UTC). **Tool:** rank #1, temperature `excursion` at samples 69–72, about 4.9 km. *"−18.2 vs neighbour median −19.6: 9.4 robust SDs."*

**Reading.** Temperature rises 1.6 °C in one 60 m step, from −19.8 to −18.2 °C, at the moment RH peaks at 90 %. RH then falls steadily to 61 % over the next 600 m, and temperature resumes a normal lapse rate (about −0.35 °C per sample) *from the new, warmer level*. That is what flying out of a cloud top through its capping inversion looks like. A sensor glitch would show the reading jumping and then falling back, with humidity unaffected.

**Verdict: atmospheric feature; the label is wrong.** The spike rule's "does it return?" check compares against the 5 samples just before the event. Those samples were already flattening at the base of the inversion, so the warm step looks as if it returns. The report still gives a reviewer what they need to decide: the companion RH trace, the altitude change and the raw rows. But the `excursion` label should not be trusted alone. I did not tune the rule on this one real event. A longer pre-event baseline is a candidate fix, to be judged on the benchmark first.

---

## 3. Ambiguous: a strong low-level inversion the archive calls bad

![](3_ambiguous.png)

**Flight** 201701312230 (2017-01-31 22:30 UTC, Boise). **Tool:** rank #1, RH `review` at samples 11–12, about 1.25 km. *"83.5 vs neighbour median 76.2: 7.0 robust SDs; does not return to the earlier trend (stays −17.1 off: step or layer?)."* The temperature jump itself is **not** flagged.

| Sample | Height (m) | T (°C) | RH (%) | Archive QC (T / RH) |
|---|---|---|---|---|
| 11 | 1226 | −6.9 | 79.8 | good / good |
| 12 | 1266 | −6.0 | 83.5 | questionable / questionable |
| 13 | 1302 | −2.4 | 77.6 | **bad / bad** |
| 14 | 1335 | +1.6 | 66.9 | **bad / bad** |
| 15 | 1366 | +1.6 | 57.5 | good / good |

**Reading.** Temperature climbs 8.5 °C across about 110 m and then stays warm. RH peaks just below the jump and falls away above it. The archive's automated checks flag lapse rates beyond about 50 K/km, and this one is roughly 77 K/km, so the jump is marked bad. But late January over Boise is classic cold-pool season. A saturated layer of trapped valley air under a sharp, warm, dry inversion is meteorologically plausible, and the profile above the jump is smooth and consistent.

**Verdict: ambiguous. This is the hardest event in the set.** The two automated systems disagree for different reasons. The archive sees an impossible-looking lapse rate. The tool sees a cloud-top-like boundary, labels it `review`, and does not flag the temperature step at all, because a step that never returns is not a spike, a stuck reading or a temporary shift. Resolving it needs information outside a single profile: a nearby surface station or another sounding from the same night. Until then the right output is *review*, not *fault*.

---

## 4. Worked failure case: the documented wet-bulbing is missed

![](4_failure_wetbulbing.png)

**Flight** 201703091330 (2017-03-09 13:30 UTC). The dataset readme lists one known sensor problem in the whole campaign: *"201703091330 – wetbulbing 540mb."* **Tool:** nothing, not even in the full list, between samples 85 and 115.

**What happened.** Leaving a saturated layer (RH 90 % falling to 55 %), the temperature sensor is still wet. Evaporation cools it, so it reads too cold and then recovers over about 2 minutes. In the data, temperature levels off around −18.2 °C for about 8 samples (17–18 min) while the balloon climbs about 200 m, then resumes. The archive flags samples 91–109 as questionable. Its ascent-rate and lapse-rate checks fired because the balloon also slowed, from about 3.4 to 2 m/s.

**Why each rule misses it.**

| Rule | Why it stays silent |
|---|---|
| Spike | No single sample leaves its neighbours. The bias builds and decays smoothly. |
| Stuck | The plateau wobbles by ±0.1 °C (a range of 0.2), more than the one-step tolerance. |
| Temporary shift | There is no abrupt edge to pair. The onset is gradual, over 5–6 samples. |
| Isolation Forest | Residual, jump and run length all look ordinary, sample by sample. |

**Lesson.** The three supported fault shapes are all *abrupt*. Wet-bulbing is a slow, self-recovering bias tied to leaving cloud, closer to the drift that the brief puts out of scope. A targeted check would look for a sub-adiabatic plateau that coincides with a sharp RH drop, but it would also fire at genuine cloud tops (example 2). That trade-off is exactly what a single profile cannot settle, so it is recorded here rather than tuned away.
