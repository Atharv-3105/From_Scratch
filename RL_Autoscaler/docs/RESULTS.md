# Final results

**On unseen functions and unseen days, PPO has 41/22/17% (rho = 3/10/30) less avoidable cost than the tuned hybrid
histogram policy. It ties with the lookup table at rho = 3 and 10 and beats it by 6% at rho = 30.** Avoidable cost is the cost above
the oracle.

## How the test was run

- Code committed (b754821, 2026-12-01 16:26) before any test cell was scored. Each cell was scored once (16:28 - 16:44).
- 9 models: rho in {3, 10, 30} x seeds {0, 1, 2}, 100 iterations, gamma 0.9, always `ckpt_100.pt`. No seed was dropped.
- Baselines use the settings chosen on validation. The lookup table is fitted on the train cell and selected on validation.
- "PPO" averages the three seeds per function. ± is the SD over seeds. Intervals are 95% paired bootstrap intervals over
  functions, so they do not include seed luck. Verdict: better / worse if the interval excludes 0, otherwise tie.
- Reward per function-day. Positive difference = PPO is better. Many groups are compared, so some verdicts near 0 are chance.
- Cells, decided before opening: **`test_both`** (new functions, new days) is the headline; `test_days` (known functions,
  new days) is second; `test_functions` is third because it leaks a little (see Limitations).
- The test set is now spent: nothing may be tuned, retrained or swapped because of these numbers.

## Headline: test_both (454 functions, 814 function-days)

| rho | PPO (mean ± SD, 3 seeds) | PPO - hybrid | PPO - table | PPO - fixed | PPO - HPA | PPO - seasonal |
|---|---|---|---|---|---|---|
| 3 | -87.49 ± 0.54 | +53.4 [41.4, 66.2] better | +1.2 [-0.3, 2.5] tie | +251.3 [215.4, 286.9] better | +251.8 [215.8, 287.5] better | +293.0 [259.2, 329.3] better |
| 10 | -155.72 ± 0.42 | +39.0 [25.9, 51.2] better | +1.1 [-1.0, 3.6] tie | +289.7 [252.6, 327.3] better | +314.5 [277.3, 351.0] better | +270.3 [236.0, 307.7] better |
| 30 | -292.24 ± 0.83 | +54.6 [25.1, 85.6] better | +17.3 [6.7, 28.4] better | +347.9 [294.8, 402.1] better | +356.9 [306.1, 411.1] better | +264.0 [220.4, 316.2] better |

| rho | policy | reward/day | cost above oracle | mean cold % | wasted GB-min/day | flaps/hour |
|---|---|---|---|---|---|---|
| 3 | ppo | -87.5 | 76.6 | 32.0 | 37.0 | 5.98 |
| 3 | lookup | -88.7 | 77.8 | 48.2 | 34.6 | 6.02 |
| 3 | hybrid | -140.8 | 130.0 | 23.9 | 54.0 | 5.95 |
| 3 | fixed | -338.8 | 327.9 | 51.5 | 82.1 | 1.29 |
| 3 | hpa | -339.3 | 328.4 | 51.7 | 82.1 | 1.28 |
| 3 | seasonal | -380.5 | 369.6 | 21.3 | 91.3 | 1.12 |
| 3 | oracle | -10.9 | 0.0 | 0.0 | 0.0 | 7.73 |
| 10 | ppo | -155.7 | 141.1 | 28.3 | 43.9 | 6.21 |
| 10 | lookup | -156.8 | 142.2 | 27.6 | 45.3 | 6.35 |
| 10 | hybrid | -194.7 | 180.1 | 23.9 | 54.0 | 5.95 |
| 10 | fixed | -445.4 | 430.8 | 47.6 | 116.5 | 0.70 |
| 10 | hpa | -470.2 | 455.6 | 46.1 | 125.2 | 0.52 |
| 10 | seasonal | -426.0 | 411.4 | 21.3 | 91.3 | 1.12 |
| 10 | oracle | -14.6 | 0.0 | 0.0 | 0.0 | 7.73 |
| 30 | ppo | -292.2 | 267.0 | 24.7 | 51.7 | 6.18 |
| 30 | lookup | -309.6 | 284.3 | 23.0 | 78.1 | 6.84 |
| 30 | hybrid | -346.8 | 321.5 | 21.9 | 58.7 | 5.79 |
| 30 | fixed | -640.2 | 614.9 | 44.5 | 170.0 | 0.48 |
| 30 | hpa | -649.1 | 623.8 | 46.1 | 125.2 | 0.52 |
| 30 | seasonal | -556.3 | 531.0 | 21.3 | 91.3 | 1.12 |
| 30 | oracle | -25.3 | 0.0 | 0.0 | 0.0 | 7.73 |

## test_days (2,037 functions, 3,612 function-days)

| rho | PPO (mean ± SD, 3 seeds) | PPO - hybrid | PPO - table | PPO - fixed | PPO - HPA | PPO - seasonal |
|---|---|---|---|---|---|---|
| 3 | -83.70 ± 0.25 | +61.6 [55.7, 68.0] better | +1.8 [0.6, 3.0] better | +232.1 [216.4, 248.7] better | +232.5 [216.8, 249.2] better | +281.7 [264.7, 298.7] better |
| 10 | -153.19 ± 0.44 | +47.9 [41.6, 54.5] better | +0.0 [-2.2, 2.0] tie | +290.8 [269.9, 311.7] better | +297.9 [278.4, 318.1] better | +251.2 [233.8, 267.4] better |
| 30 | -276.83 ± 0.76 | +81.6 [68.8, 94.5] better | +5.8 [0.3, 11.0] better | +308.8 [285.3, 333.1] better | +330.1 [302.2, 357.7] better | +239.0 [212.9, 265.6] better |

| rho | policy | reward/day | cost above oracle | mean cold % | wasted GB-min/day | flaps/hour |
|---|---|---|---|---|---|---|
| 3 | ppo | -83.7 | 73.6 | 34.2 | 20.8 | 5.15 |
| 3 | lookup | -85.5 | 75.4 | 47.2 | 21.0 | 5.15 |
| 3 | hybrid | -145.3 | 135.2 | 25.8 | 40.1 | 4.74 |
| 3 | fixed | -315.8 | 305.7 | 52.1 | 65.3 | 1.46 |
| 3 | hpa | -316.2 | 306.1 | 52.2 | 65.2 | 1.45 |
| 3 | seasonal | -365.4 | 355.3 | 21.9 | 94.4 | 1.15 |
| 3 | oracle | -10.1 | 0.0 | 0.1 | 0.0 | 6.86 |
| 10 | ppo | -153.2 | 138.9 | 29.9 | 29.0 | 5.05 |
| 10 | lookup | -153.2 | 139.0 | 29.7 | 30.5 | 5.04 |
| 10 | hybrid | -201.1 | 186.8 | 25.8 | 40.1 | 4.74 |
| 10 | fixed | -444.0 | 429.7 | 47.3 | 88.1 | 0.83 |
| 10 | hpa | -451.1 | 436.8 | 43.0 | 96.0 | 0.46 |
| 10 | seasonal | -404.4 | 390.1 | 21.9 | 94.4 | 1.15 |
| 10 | oracle | -14.3 | 0.0 | 0.1 | 0.0 | 6.86 |
| 30 | ppo | -276.8 | 250.6 | 25.7 | 37.5 | 4.93 |
| 30 | lookup | -282.6 | 256.4 | 23.7 | 47.1 | 5.70 |
| 30 | hybrid | -358.5 | 332.2 | 22.9 | 51.5 | 4.29 |
| 30 | fixed | -585.6 | 559.4 | 41.2 | 116.8 | 0.39 |
| 30 | hpa | -606.9 | 580.7 | 43.0 | 96.0 | 0.46 |
| 30 | seasonal | -515.8 | 489.6 | 21.9 | 94.4 | 1.15 |
| 30 | oracle | -26.2 | 0.0 | 0.1 | 0.0 | 6.86 |

## test_functions (633 functions, 4,973 function-days)

| rho | PPO (mean ± SD, 3 seeds) | PPO - hybrid | PPO - table | PPO - fixed | PPO - HPA | PPO - seasonal |
|---|---|---|---|---|---|---|
| 3 | -75.36 ± 1.53 | +53.5 [45.8, 62.3] better | +10.1 [8.1, 12.1] better | +195.4 [169.4, 223.9] better | +195.7 [169.6, 224.4] better | +234.0 [205.8, 262.1] better |
| 10 | -139.39 ± 1.51 | +37.2 [28.8, 46.1] better | +15.8 [12.5, 19.6] better | +218.1 [188.7, 248.2] better | +236.6 [207.4, 265.0] better | +258.9 [226.0, 292.8] better |
| 30 | -251.86 ± 1.33 | +54.0 [31.2, 77.2] better | +28.4 [19.0, 39.0] better | +256.8 [216.9, 298.8] better | +257.8 [223.0, 295.9] better | +400.7 [342.2, 461.2] better |

| rho | policy | reward/day | cost above oracle | mean cold % | wasted GB-min/day | flaps/hour |
|---|---|---|---|---|---|---|
| 3 | ppo | -75.4 | 68.1 | 46.7 | 11.6 | 4.62 |
| 3 | lookup | -85.5 | 78.2 | 55.2 | 11.4 | 4.34 |
| 3 | hybrid | -128.9 | 121.6 | 37.6 | 28.0 | 4.33 |
| 3 | fixed | -270.8 | 263.5 | 50.6 | 48.1 | 1.12 |
| 3 | hpa | -271.1 | 263.9 | 50.7 | 48.1 | 1.12 |
| 3 | seasonal | -309.3 | 302.1 | 37.4 | 61.6 | 1.57 |
| 3 | oracle | -7.2 | 0.0 | 0.0 | 0.0 | 6.08 |
| 10 | ppo | -139.4 | 132.2 | 41.5 | 19.1 | 4.83 |
| 10 | lookup | -155.2 | 147.9 | 44.3 | 20.5 | 4.68 |
| 10 | hybrid | -176.6 | 169.4 | 37.6 | 28.0 | 4.33 |
| 10 | fixed | -357.5 | 350.3 | 46.7 | 62.0 | 0.61 |
| 10 | hpa | -376.0 | 368.7 | 45.3 | 67.7 | 0.45 |
| 10 | seasonal | -398.3 | 391.1 | 37.4 | 61.6 | 1.57 |
| 10 | oracle | -7.2 | 0.0 | 0.0 | 0.0 | 6.08 |
| 30 | ppo | -251.9 | 244.6 | 34.8 | 28.9 | 4.71 |
| 30 | lookup | -280.3 | 273.0 | 36.3 | 36.3 | 5.28 |
| 30 | hybrid | -305.8 | 298.6 | 35.7 | 34.1 | 4.09 |
| 30 | fixed | -508.7 | 501.4 | 43.9 | 81.7 | 0.42 |
| 30 | hpa | -509.7 | 502.5 | 45.3 | 67.7 | 0.45 |
| 30 | seasonal | -652.5 | 645.3 | 37.4 | 61.6 | 1.57 |
| 30 | oracle | -7.2 | 0.0 | 0.0 | 0.0 | 6.08 |

## Validation, for reference (487 functions, 850 function-days)

| rho | PPO (mean ± SD, 3 seeds) | PPO - hybrid | PPO - table | PPO - fixed | PPO - HPA | PPO - seasonal |
|---|---|---|---|---|---|---|
| 3 | -94.67 ± 0.39 | +41.1 [34.9, 48.0] better | +1.4 [0.7, 2.2] better | +214.3 [181.2, 246.6] better | +214.8 [181.6, 247.1] better | +268.5 [233.0, 304.0] better |
| 10 | -195.89 ± 0.77 | +34.4 [26.1, 43.1] better | +2.4 [0.2, 5.3] better | +253.6 [216.0, 293.2] better | +260.9 [225.2, 296.8] better | +255.4 [216.1, 295.8] better |
| 30 | -426.62 ± 3.03 | +55.3 [30.3, 80.2] better | +20.6 [12.9, 29.4] better | +268.1 [225.0, 312.6] better | +286.8 [239.6, 332.6] better | +276.3 [217.3, 344.8] better |

Avoidable cost PPO saves, % at rho 3/10/30:

| cell | vs hybrid | vs table |
|---|---|---|
| test_both | 41/22/17 | 2/1/6 |
| test_days | 46/26/25 | 2/0/2 |
| test_functions | 44/22/18 | 13/11/10 |
| val | 39/23/22 | 2/2/9 |

## Per group, test_both

PPO minus hybrid:

| rho | rare | periodic | bursty | normal | hot |
|---|---|---|---|---|---|
| 3 | +34.0 [28.7, 39.3] better | +46.4 [32.2, 69.1] better | +61.1 [30.6, 106.9] better | +99.1 [55.4, 142.9] better | +7.9 [3.4, 13.3] better |
| 10 | +31.4 [25.4, 38.1] better | +43.2 [27.5, 61.1] better | +61.9 [33.9, 99.5] better | +29.9 [-21.5, 76.9] tie | +28.2 [11.6, 47.6] better |
| 30 | +36.9 [23.7, 49.9] better | +43.2 [8.6, 80.2] better | +160.2 [93.5, 232.0] better | +7.3 [-128.3, 117.2] tie | +106.3 [44.1, 176.6] better |

PPO minus lookup table:

| rho | rare | periodic | bursty | normal | hot |
|---|---|---|---|---|---|
| 3 | +1.3 [0.3, 2.7] better | +1.1 [-1.6, 3.0] tie | +0.7 [-2.6, 3.2] tie | +1.8 [-2.5, 5.8] tie | +0.8 [-0.6, 3.3] tie |
| 10 | +0.2 [-1.0, 1.3] tie | -0.6 [-2.2, 0.7] tie | +7.1 [-1.1, 17.8] tie | +1.4 [-6.2, 11.4] tie | -0.3 [-1.5, 0.7] tie |
| 30 | +3.5 [0.2, 7.2] better | +36.1 [19.9, 53.6] better | -5.3 [-29.6, 23.9] tie | +24.2 [-15.1, 61.0] tie | -0.7 [-7.4, 3.6] tie |

PPO minus fixed keep-alive:

| rho | rare | periodic | bursty | normal | hot |
|---|---|---|---|---|---|
| 3 | +19.1 [14.5, 24.0] better | +420.5 [344.2, 503.3] better | +62.1 [30.8, 108.1] better | +462.9 [367.7, 561.4] better | +4.7 [1.5, 8.5] better |
| 10 | +35.3 [25.4, 47.1] better | +515.6 [435.1, 603.3] better | +89.3 [45.3, 148.5] better | +455.5 [358.8, 559.3] better | +2.2 [-0.6, 6.0] tie |
| 30 | +67.7 [44.3, 94.4] better | +689.7 [577.0, 797.9] better | +87.4 [10.4, 177.9] better | +416.5 [271.5, 575.2] better | -10.7 [-27.1, -0.4] worse |

The same numbers for the other cells are in `docs/results/*_versus.csv`.

## Where PPO does not win

1. **Cold starts.** The hybrid has a lower mean cold-start % at every rho on test_both. PPO wastes 31/19/12% less memory
   (rho 3/10/30). It wins the weighted cost, not both metrics.
2. **The lookup table.** A tie at rho 3 and 10 on test_both, and exactly 0.0 at rho 10 on test_days. At rho 30 the gain is
   +17.3 on test_both but only +5.8 (lower bound 0.3) on test_days.
3. **Hot functions, rho 30.** Fixed keep-alive beats PPO by 10.7 on test_both. The other two test cells lean the same way but are ties.
4. **Bursty functions, rho 30.** The table beats PPO by 16.7 on test_days.
5. **Normal functions, rho 30.** A tie with the hybrid on test_both and test_functions.
6. **Flapping.** About 6 direction changes per hour on test_both, like the hybrid and the table, far more than fixed and HPA.

## Limitations

- **The oracle is not free of cost.** A pool may not exceed twice the function's train peak (`max_pool`), so demand above it is
  a cold start for every policy, and the oracle also pays for starts. Hence "cost above the oracle".
- **test_functions leaks.** `max_pool`, `scale` and the average duration come from train days, which are the days this cell is
  scored on. PPO sees `scale` and the duration in its features. The cell also has early days with little gap history, which may
  hurt the table more. The large wins over the table here cannot be attributed, so they are not a headline.
- **A simulator, not a cluster.** One-minute steps, a pool is ready instantly at the start of its minute, concurrency 1, average durations.
- **Memory.** 82% of the functions are in multi-function apps and the trace has memory per app, so GB-minutes are double-counted.
- **Silent days** are only added between a function's first and last day ("inside"). The "to_end" sensitivity check was not run.
- **Demand does not react to the policy**, and gamma = 0 works as well as 0.9 (`docs/ABLATIONS.md`): this is a learned per-minute
  decision rule, not long-horizon planning.

## Files

`docs/results/{cell}_scores.parquet` are the raw scores (one row per rho, policy and function), `_metrics.csv` all metrics with
intervals, `_versus.csv` the paired differences, `_seeds.csv` the spread over seeds. To rebuild the CSVs without scoring anything:
copy the parquet files to `reports/final/` and run `python -m scripts.run_final --cell test_both` (it reuses saved scores).
