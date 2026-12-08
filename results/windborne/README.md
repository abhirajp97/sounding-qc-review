# Transfer test: SNOWIE-frozen detectors on WindBorne flights

Aggregates only; WindBorne observations are not redistributed. Rates are alerts per hour of
observed data per channel (temperature and RH counted separately), split by flight phase from
the 60 s smoothed vertical speed (level = |w| <= 1 m/s). Phases with under an hour of data
are left blank; hours are shown next to each rate.

## Data

| missions | hours | share_level | share_ascent | share_descent | missions_with_temperature | missions_with_humidity | temperature_step_c | humidity_step_pct | temperature_repeat_share | humidity_repeat_share | humidity_step_pct_p90_mission | humidity_exactly_zero_share | snowie_humidity_exactly_zero_share | snowie_temperature_step_c | snowie_humidity_step_pct | snowie_temperature_repeat_share | snowie_humidity_repeat_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 53.0 | 1588.4 | 0.942 | 0.022 | 0.029 | 42.0 | 36.0 | 0.28 | 0.24 | 0.686 | 0.67 | 0.646 | 0.196 | 0.0 | 0.3 | 0.8 | 0.069 | 0.049 |

## Alerts per observed channel-hour

| method | data | flights | observed_channel_hours | alerts | alerts_per_hour |
|---|---|---|---|---|---|
| A_baseline (frozen) | SNOWIE | 34 | 57.8 | 52 | 0.9 |
| A_baseline (frozen) | WindBorne | 53 | 1711.0 | 6596 | 3.855 |
| B_robust (frozen) | SNOWIE | 34 | 57.8 | 52 | 0.9 |
| B_robust (frozen) | WindBorne | 53 | 1711.0 | 3968 | 2.319 |
| B_robust + instrument step | WindBorne | 53 | 1711.0 | 1279 | 0.748 |

## By flight phase

![alerts per hour by phase](rates_by_phase.png)

| method | data | ascent (alerts per channel-hour) | descent (alerts per channel-hour) | level (alerts per channel-hour) | ascent (channel-hours) | descent (channel-hours) | level (channel-hours) |
|---|---|---|---|---|---|---|---|
| A_baseline (frozen) | SNOWIE | 0.9 | nan | nan | 57.6 | 0.0 | 0.2 |
| A_baseline (frozen) | WindBorne | 0.9 | 1.65 | 4.06 | 57.0 | 73.9 | 1580.0 |
| B_robust (frozen) | SNOWIE | 0.88 | nan | nan | 57.6 | 0.0 | 0.2 |
| B_robust (frozen) | WindBorne | 3.68 | 3.87 | 2.2 | 57.0 | 73.9 | 1580.0 |
| B_robust + instrument step | WindBorne | 1.67 | 1.39 | 0.68 | 57.0 | 73.9 | 1580.0 |

## WindBorne alerts by phase, channel and kind

| method | phase | channel | excursion | review | shift | spike | stuck |
|---|---|---|---|---|---|---|---|
| A_baseline (frozen) | ascent | rh_pct | 0 | 0 | 0 | 5 | 13 |
| A_baseline (frozen) | ascent | temp_c | 0 | 0 | 0 | 3 | 30 |
| A_baseline (frozen) | descent | rh_pct | 0 | 0 | 0 | 9 | 18 |
| A_baseline (frozen) | descent | temp_c | 0 | 0 | 0 | 6 | 89 |
| A_baseline (frozen) | level | rh_pct | 0 | 0 | 0 | 6 | 2535 |
| A_baseline (frozen) | level | temp_c | 0 | 0 | 0 | 86 | 3789 |
| B_robust (frozen) | ascent | rh_pct | 6 | 101 | 3 | 33 | 19 |
| B_robust (frozen) | ascent | temp_c | 0 | 28 | 9 | 0 | 11 |
| B_robust (frozen) | descent | rh_pct | 11 | 103 | 1 | 54 | 38 |
| B_robust (frozen) | descent | temp_c | 2 | 58 | 13 | 1 | 5 |
| B_robust (frozen) | level | rh_pct | 337 | 1248 | 28 | 799 | 93 |
| B_robust (frozen) | level | temp_c | 87 | 589 | 244 | 38 | 9 |
| B_robust + instrument step | ascent | rh_pct | 2 | 51 | 1 | 12 | 25 |
| B_robust + instrument step | ascent | temp_c | 0 | 0 | 0 | 0 | 4 |
| B_robust + instrument step | descent | rh_pct | 5 | 38 | 0 | 18 | 41 |
| B_robust + instrument step | descent | temp_c | 0 | 0 | 0 | 0 | 1 |
| B_robust + instrument step | level | rh_pct | 128 | 521 | 6 | 356 | 63 |
| B_robust + instrument step | level | temp_c | 0 | 0 | 0 | 0 | 6 |

## How concentrated are the alerts?

Share of each method's WindBorne alerts coming from its busiest missions.

| method | missions_with_alerts | missions_observed | share_top_1 | share_top_3 | share_top_10pct |
|---|---|---|---|---|---|
| A_baseline (frozen) | 40 | 43 | 0.081 | 0.199 | 0.257 |
| B_robust (frozen) | 39 | 43 | 0.071 | 0.197 | 0.197 |
| B_robust + instrument step | 33 | 43 | 0.192 | 0.429 | 0.429 |
