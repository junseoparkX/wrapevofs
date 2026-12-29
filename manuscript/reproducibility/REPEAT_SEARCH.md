# Repeating only the exchange proposals

Use this example to estimate how often rerunning a search on **one fixed development matrix** changes the selected features. It implements the forced, eight-feature comparison in Supplementary Method S1.25. Its screen and search budget are illustrative. To reproduce the full public cohort protocol, including its transformation and outer evaluations, use `cohort/`.

## Run the example

Use the environment in the main README. From `WrapEvoFS_review`, with Python assertions enabled, run

```sh
python -B repeat_search.py --out ../example_single
python -B repeat_search.py --operator double --out ../example_double
python -B repeat_search.py --check --out ../example_single
python -B repeat_search.py --check --out ../example_double
```

The first two commands generate the same synthetic development data (160 observations, 32 predictors, generator seed 431). Each command uses one CPU thread for model fits. A new analysis requires a fresh destination. The final commands read existing decisions and check the selections, pair table and means without fitting models.

## Supply development data

Use a UTF-8 CSV with a header, one row per independent observation, a categorical column named `label` and uniquely named finite numeric predictors. Include at least four complete rows per class and two or more classes. Keep any patient identifiers, row indices, held-out observations and fields derived from the outcome out of the predictors. Apply any required measurement transformation before running the script. The example needs at least 12 correlation groups after screening.

```sh
python -B repeat_search.py --csv development.csv --out ../my_single
python -B repeat_search.py --csv development.csv --operator double --out ../my_double
python -B repeat_search.py --check --out ../my_single
```

These outputs include feature names and internal development scores. Keep them within the approved analysis environment. For nested evaluation, construct the input afresh from the training rows of each outer split, then seal the choices before opening its held-out outcomes.

## What stays fixed

1. Remove constant columns and retain up to 60 predictors by the univariate F statistic, with ties resolved by input order. Preserve their input order. Form correlation groups once. Use the same ordered representatives, grouped start of eight features and four protected features for all 100 runs.
2. Keep `random_state=42` for initialization and the three shuffled stratified search folds. The 24-tree search forests use seeds 42, 43 and 44 across the folds. Keep seed 342 for both the common set of three rescoring folds and each 64-tree rescoring forest. The two splits have separate roles and both remain unchanged across schedules. Changing the top-level random state would also change development choices.
3. Set the exchange operator once per invocation. Each run compares the unchanged start and 12 distinct proposals (three generations of four). Every proposal exchanges either one or two unprotected features relative to that start. The recorded automatic branch is descriptive. The example explicitly invokes the chosen operator.
4. Vary only the proposal seed, using 10001 through 10100 in 20 consecutive groups of five. For each group, rescore all five outputs, retain every run within 0.01 AUROC of the highest development score and apply all four rules to this same set.
5. Compare all 190 unordered pairs of the 20 choices separately for each rule. Pairs reuse choices, so they are dependent. A replacement counts one removal and its corresponding addition for equal-sized panels. For unequal sizes report removals and additions separately.

## Read the output

- `decisions.json` records the fixed configuration, feature order, starting panel, protected set, fold fingerprints, forest seeds, and a digest of the fixed inputs in every group. For each run it gives the actual proposal seed, number and ordered fingerprint of the proposals, chosen features and three development scores. Eligible and selected run indices are zero based. The script uses the study snapshot under `software/src` and the double-exchange operator in `exchange_distance/`.
- `pairs.csv` has 190 rows per rule, keyed by the first seeds of the two schedules. `run` sums Jaccard similarity over all eligible runs. `mode` uses eligible frequency, `best` the highest development score and `unique` one vote per distinct eligible panel. A panel contributes its similarity to itself. Ties use higher score, smaller size and the stable mask hash in that order. `start` is the fixed reference.
- `summary.json` gives mean replacements, the proportion of identical panels and mean Jaccard similarity. A value of 0.5 replacements means 95 replacements across 190 pairs. A constant output can have zero turnover regardless of predictive value. These results measure sensitivity to proposal randomness. Assess discrimination separately using held-out data.

## Reference check on synthetic data

| Operator | Rule | Pairs | Mean replacements | Exact proportion | Mean Jaccard |
| --- | --- | ---: | ---: | ---: | ---: |
| Single | run | 190 | 1.5105 | 0.1158 | 0.6922 |
| Single | mode | 190 | 1.4737 | 0.1421 | 0.6999 |
| Single | best | 190 | 1.2789 | 0.2000 | 0.7371 |
| Single | unique | 190 | 1.4789 | 0.1211 | 0.6980 |
| Double | each of the four rules | 190 each | 2.0368 | 0.0158 | 0.6023 |
| Either | start | 190 each | 0 | 1 | 1 |

These numbers check wiring in the study environment. The four rules can agree, or any one can show greater turnover on a particular data set. Library and platform changes can affect the fits. Use the example to verify your own fixed inputs and pair counts before interpreting your results.

