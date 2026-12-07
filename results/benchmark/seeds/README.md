# Benchmark across seeds

Each seed redraws the launch-day split and the injected faults, then repeats fit -> calibrate on validation -> freeze -> score test.

## Test recall and burden (alerts per unmodified test flight)

| method | seeds | test_recall_mean | test_recall_min | test_recall_max | test_burden_mean | test_burden_min | test_burden_max |
|---|---|---|---|---|---|---|---|
| A_baseline | 8 | 0.372 | 0.273 | 0.458 | 1.876 | 0.86 | 2.75 |
| B_robust | 8 | 0.408 | 0.339 | 0.473 | 1.478 | 0.44 | 2.17 |
| C_iforest | 8 | 0.118 | 0.073 | 0.156 | 1.34 | 0.67 | 2.0 |
| C_iforest_no_context | 8 | 0.216 | 0.162 | 0.277 | 1.638 | 0.83 | 2.56 |

## ML ship decision per seed

| seed | events_found_by_C_not_B | distinct_flights_with_extra_finds | C_to_B_test_burden_ratio | ship_ml_ranker |
|---|---|---|---|---|
| 1 | 9 | 5 | 3.02 | False |
| 2 | 10 | 5 | 1.38 | False |
| 3 | 2 | 2 | 0.79 | False |
| 4 | 6 | 5 | 0.5 | True |
| 5 | 0 | 0 | 0.38 | False |
| 6 | 2 | 2 | 1.33 | False |
| 7 | 1 | 1 | 1.23 | False |
| 8 | 2 | 2 | 0.46 | False |
