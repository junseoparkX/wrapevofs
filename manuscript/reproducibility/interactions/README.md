# Supplementary Figure S31

Run from `WrapEvoFS_review` with the dependencies in `requirements.txt`. These simulations use the generator, recovery metrics and forest settings in `simulation.py`. They use no participant data or evolutionary search.

```sh
python -B interactions/replay.py check
python -B interactions/replay.py refit --ids 2000 2020 --scenario interaction --out ../s31_example
python -B interactions/replay.py refit --out ../s31_all
```

`check` verifies the draw map, training inputs shared across the two experiments, random re-pairings and score inventory. It recomputes both sets of summaries and paired intervals from the archived scores without fitting a model. The second command regenerates two training draws and fits seven forests. The last command regenerates all 1,000 scenario–draw combinations and fits 720 forests. Use a new or empty output directory. The script compares training choices with the archive, saves them in `training.json` before test scoring and checks each regenerated score against its reference (absolute tolerance 1e-12). It writes the aggregate tables for each complete experiment.

## Draw map

[draws.csv](draws.csv) applies separately to all four scenarios. Each replicate r uses `SeedSequence([20261211, r]).spawn(3)` for the common column layout, 240 training observations and 600 independent test observations, in that order. Matching training and test IDs identify the two separate random streams for that replicate. A blank test ID means no fit for that panel.

| Panel | Training IDs | Test IDs | Source for plotted values |
| --- | --- | --- | --- |
| a | 2000–2249 | None | `pairs/summary.csv` gives direct and proxy-aware fractions in `any_pair` and `any_group_pair`. Multiply by 100. |
| b | 2000–2019 | Same IDs | `pairs/paired.csv`, rows with `measure=auc`, hybrid minus each control |
| c | 2020–2049 | Same IDs | `products/paired.csv`, ranked products minus `hybrid` or `shuffled` |

Each ID pairs additive and interaction outcomes with and without correlated proxies. Panel a uses the two interaction scenarios. The two correlated recovery definitions use the same draws. Panels b and c use disjoint subsets of the training draws in the screen experiment.

## Selection and scoring

`pairs/screens.json` records the 60 columns for each screen in input order. ANOVA60 keeps the top 60 training F statistics. Random fill keeps the top 30 and samples 30 remaining columns without replacement using `default_rng([20261212, r])`. The hybrid keeps the top 30 and chooses 15 disjoint pairs among the other 970 columns. At each step it maximises the absolute mean product of two standardised predictors and the standardised training outcome, then removes both endpoints. Recovery requires both members of at least one true pair. Proxy-aware recovery accepts a member of each corresponding signal group.

`products/pairs.json` indexes the 60 hybrid columns from zero. Ranked products use the chosen pairs in selection order. The shuffled control permutes the same 30 endpoint indices in ascending input order with `default_rng([20261213, r])` and groups consecutive indices into pairs. Either model appends 15 products of standardised columns to the 60 raw columns. Training means and population standard deviations apply to both samples.

All forests use 200 trees, seed 51100, balanced class weights, maximum depth 12 and minimum leaf size 2. Each `scores.csv` holds per-draw results. For each contrast within a scenario, resample paired differences with replacement 5,000 times using seed 42. The `delta`, `lower` and `upper` columns give the observed mean and the 2.5th and 97.5th percentiles of the resampled means.
