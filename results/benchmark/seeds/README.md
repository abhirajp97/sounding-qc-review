# Benchmark across seeds

Each seed redraws the launch-day split and the injected faults, then repeats fit -> calibrate on validation -> freeze -> score test.

## Test recall and burden (alerts per unmodified test flight)

| method | seeds | test_recall_mean | test_recall_min | test_recall_max | test_burden_mean | test_burden_min | test_burden_max |
|---|---|---|---|---|---|---|---|
| A_baseline | 8 | 0.372 | 0.273 | 0.458 | 1.876 | 0.86 | 2.75 |
| B_robust | 8 | 0.41 | 0.348 | 0.464 | 1.599 | 1.0 | 2.22 |
| C_iforest | 8 | 0.139 | 0.073 | 0.214 | 1.406 | 0.62 | 2.38 |
| C_iforest_no_context | 8 | 0.22 | 0.162 | 0.277 | 1.69 | 0.67 | 3.22 |

## ML ship decision per seed

| seed | events_found_by_C_not_B | distinct_flights_with_extra_finds | C_to_B_test_burden_ratio | ship_ml_ranker |
|---|---|---|---|---|
| 1 | 8 | 5 | 0.85 | True |
| 2 | 9 | 5 | 1.0 | True |
| 3 | 2 | 2 | 0.93 | False |
| 4 | 6 | 5 | 0.5 | True |
| 5 | 0 | 0 | 0.41 | False |
| 6 | 3 | 3 | 2.12 | False |
| 7 | 2 | 1 | 0.41 | False |
| 8 | 5 | 5 | 1.23 | True |
