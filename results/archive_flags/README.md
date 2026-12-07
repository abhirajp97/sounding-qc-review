# Tool alerts vs. archive QC flags (SNOWIE, all 34 flights)

Frozen model `model_B_robust.json`, no retuning. Archive flags: 2 = questionable, 3 = bad (NCAR/EOL automated checks plus visual review). A *run* is consecutive flagged samples on one channel.

|  | temp_c | rh_pct |
|---|---|---|
| tool alerts (shortlist) | 25 | 27 |
| alerts overlapping an archive Q/B flag | 2 / 25 (8 %) | 6 / 27 (22 %) |
| alerts at launch (samples 0-3) | 10 | 11 |
| archive-flagged runs | 93 | 105 |
| runs caught by an alert | 2 / 93 (2 %) | 6 / 105 (6 %) |
| runs with a pressure/ascent flag | 93 | 93 |
|   of those caught | 2 / 93 (2 %) | 6 / 93 (6 %) |
| runs on T/RH alone | 0 | 12 |
|   of those caught  | 0 | 0 / 12 (0 %) |

The archive propagates pressure and ascent-rate problems to T and RH flags, so many archive runs describe balloon motion rather than a T/RH sensor fault. Those are listed separately. Neither side is ground truth: the archive reflects its own review criteria.
