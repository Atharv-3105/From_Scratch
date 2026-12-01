# Ablations

An ablation removes or changes one part of the final model and measures what that does. It explains *why* the model
works. Ablations do **not** choose the model: the 9 final models (`runs/rho{3,10,30}_seed{0,1,2}`) were fixed first.

## Status

| Variant | Change from the final model | Seeds trained |
|---|---|---|
| `gamma0` | gamma = 0 instead of 0.9 (no planning ahead) | seed 0 only |
| `gamma099` | gamma = 0.99 instead of 0.9 | seed 0 only |
| `no_gaps` | the 8 gap features are set to zero | seed 0 only |
| `relative_only` | no "keep exactly 1 warm" action | **not run** |
| `more_actions` | two extra actions: "exactly 2 warm" and "3 x R" | **not run** |

## Results

Validation cell (850 function-days, 487 functions), rho = 30, reward per function-day, `ckpt_100.pt` (100 iterations).
Each variant is compared with the full model trained with the **same seed (0)**. The interval is a 95% paired bootstrap
over functions. A negative difference means the variant is worse. Full per-group numbers: `docs/ablations_val.csv`.

| Variant | Reward | Full model | Difference | 95% interval |
|---|---|---|---|---|
| `gamma0` | -425.6 | -430.0 | +4.4 | [0.4, 9.3] |
| `gamma099` | -445.5 | -430.0 | -15.5 | [-55.5, 8.4] |
| `no_gaps` | **-625.0** | -430.0 | **-195.0** | **[-227.4, -165.3]** |

For scale: the three full seeds score -430.0, -425.6 and -424.2 (SD 3.0), the lookup table -447.2 and the hybrid -481.9.

### What they show

1. **The gap features are essential.** Without them PPO loses 195 reward/day and is far worse than the hybrid and the
   lookup table. The loss is in `periodic` (-395), `normal` (-354) and `bursty` (-43) functions. `rare` and `hot` do not
   change. 195 is about 65 times the seed SD, so one seed is enough for this conclusion.
2. **Planning ahead showed no benefit.** gamma = 0 scores -425.6, inside the range of the full seeds (-430.0 to -424.2).
   The interval above excludes 0, but it only covers which functions were sampled, not seed luck, so it is not evidence
   that gamma = 0 is better. Likely reason: demand does not depend on our actions, so a decision mostly affects only its
   own minute.
3. **gamma = 0.99 was slower.** It was still improving when training ended (-461 at iteration 50, -445.5 at the end), so
   the claim is "slower in 100 iterations", not "worse in the end".

### Action set: indirect evidence only

No model was trained with a different action set. What we know:

- **Hindsight ceiling.** Choosing the best action every minute with perfect knowledge of the future, the six actions reach
  about -250 and a set built on `max(R, max of last 60 minutes, 1)` reaches about -237 (rho = 30, validation). So a better
  action set had about 13 points to offer. Measured once on 2026-11-29; the script is not in the repository.
- **Hot functions.** PPO is 42.6 reward/day behind fixed k = 20 on hot validation functions. Two thirds of it (28.7) is one
  function (35748): in all of its cold starts R = 1 and demand = 2, and PPO chose pool 1 although `2R = 2` was available.
  Minutes where fixed's pool is above every PPO action contributed -5.4 (in PPO's favour). So that gap comes from choices,
  not from missing actions.

## Limitations

- One seed per variant, one rho (30), validation only.
- The ablation models were trained on 2026-11-30 in a working copy of this project. Their normaliser statistics are
  identical to those of `runs/rho30_seed0` (zero for the hidden features in `no_gaps`), so they saw the same data and
  features. The full model retrained in that copy scored -430.0, like `runs/rho30_seed0`.
- `no_gaps` hides features by setting them to zero, so the network keeps its size.
- Checkpoints are in `runs/ablate_*`, which git ignores. **The numbers are kept in git, the checkpoints are not: back them up.**
- The plan also lists ablations on seasonal features, time of day, pool in the state, kappa and concurrency. Not run.

## Other training experiments at rho = 30

Not ablations of the final model, kept as a record. Rows marked * were scored before the silent days were added to the
dataset, so they must not be compared with any other number here.

| Experiment | Result | Conclusion |
|---|---|---|
| 300 iterations instead of 100 (`runs/long_rho30_seed0`) | -426.4 | inside the range of the 100-iteration seeds, so 100 was kept |
| Curriculum: 150 iterations at rho 10, then 150 at rho 30 * | -615.0, tie with the (under-tuned) hybrid | no longer needed once the gap features existed |

The 300-iteration run was trained while `gap_cv` had a bug (its mean was not divided by the count, fixed on 2026-12-01).
Its checkpoints must not be used for new results. The final models were all trained after the fix.

## A note on percentages

At rho = 30 even the oracle scores -227.7. One function-day (37069, day 11) has demand up to 350 but `max_pool` = 4 (twice
its train peak), and it costs every policy 214.7 reward/day. It cancels in all differences above, but a percentage of the
total reward understates every effect.

## How to run the ablations

**Always pass `--out`.** Without it the run is written to `runs/rho30_seed{seed}` and **overwrites a final model**.

1. Check the code (all tests must pass):

   ```powershell
   python -m pytest -q
   ```

2. Train one variant with seeds 0, 1 and 2 (about 14 minutes per model on this CPU). `gamma0`, `gamma099` and `no_gaps`
   already have seed 0, so the commands below train only seeds 1 and 2 for those.

   ```powershell
   foreach ($seed in 1, 2) { python -m scripts.train_ppo --rho 30 --seed $seed --gamma 0 --out "runs/ablate_gamma0_seed$seed" }
   ```
   ```powershell
   foreach ($seed in 1, 2) { python -m scripts.train_ppo --rho 30 --seed $seed --gamma 0.99 --out "runs/ablate_gamma099_seed$seed" }
   ```
   ```powershell
   foreach ($seed in 1, 2) { python -m scripts.train_ppo --rho 30 --seed $seed --no-gaps --out "runs/ablate_no_gaps_seed$seed" }
   ```
   ```powershell
   foreach ($seed in 0, 1, 2) { python -m scripts.train_ppo --rho 30 --seed $seed --sim-config configs/sim_relative_only.yaml --out "runs/ablate_relative_only_seed$seed" }
   ```
   ```powershell
   foreach ($seed in 0, 1, 2) { python -m scripts.train_ppo --rho 30 --seed $seed --sim-config configs/sim_more_actions.yaml --out "runs/ablate_more_actions_seed$seed" }
   ```

   Add `--wandb` to log a run. `--rho` overrides the `rho` in the config file.

3. Build the table. Untrained variants and seeds are skipped, and every variant is compared on the seeds it shares with
   the full model. It prints the overall rows and rewrites `docs/ablations_val.csv`:

   ```powershell
   python -m scripts.run_ablations
   ```

To add a variant: add one line to `VARIANTS` in `scripts/run_ablations.py`, and train it into the folder named there.
