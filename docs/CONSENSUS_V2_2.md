# WrapEvoFS v2.2 · Compact consensus search

This is a separate training-only entry point in the v2.2 research track. It leaves the [unconstrained Pareto search](PARETO_V2_2.md) and the released pipeline unchanged.

## Fit a training partition

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -B -m wrapevofs.consensus_cli --csv train.csv --target label --drop-columns id --out results
```

Use an already split, finite numeric predictor matrix with unique column names. Leave outcomes and sample identifiers out of the predictors. Fit any imputation, preprocessing and screening inside the training split. Group repeated observations by subject before splitting. The selector itself uses stratified rows and assumes one independent row per subject.

```python
from wrapevofs import ConsensusConfig, run_consensus_search

config = ConsensusConfig(band_min=5, band_max=8, core_size=4)
result = run_consensus_search(X_train, y_train, config=config)
chosen = result.choices["band"]
print(result.metadata["core_features"])
print(chosen.features, chosen.score, chosen.stability, chosen.redundancy)
result.save("results")
```

The program accepts an aligned DataFrame and Series. There is no RFECV input. Set `core_size=0` for an unprotected search. A core must be smaller than the lower size bound to leave room for evolution. The upper bound is capped at the number of available predictors. The default 5–8 interval requires at least five columns.

## Procedure

1. Draw 20 stratified training subsamples, each with 80% of the observations of each class rounded down and at least one observation per class. Sample without replacement within each draw.
2. Refit a 48-tree balanced random forest at each elimination step. Keep the more important half of the remaining features, rounding up and stopping at the upper bound. Break exact importance ties with the seeded generator. Refit once at the final size. Rank all features by how often they survived, breaking ties by summed importance in these final fits and then by name.
3. Protect the first four ranked predictors by default. The free chromosome contains only the remaining positions. Initialization includes nested prefixes of size 5 through 8 when feasible and uses frequency-weighted sampling for other candidates.
4. NSGA-II evaluates up to 16 unique candidates per generation for 6 generations including initialization. Maximize mean three-fold macro OvR AUROC and mean Jaccard against all 20 refitted sets. Minimize feature count and mean absolute pairwise Spearman correlation. The AUROC forests use 24 trees and the same folds and random seeds across candidates. The Jaccard calculation groups integer intersection counts and converts the rational mean to a float once.
5. Recompute the Pareto front over every distinct evaluated mask. Among the candidates within 0.01 AUROC of the best development score, select the one with the largest refit agreement. Ties favor less redundancy, higher AUROC, fewer features and then the mask hash. This choice is named `band`. Because every candidate is in the requested interval, `stable` is identical and `frontier` equals `band_frontier`. The other presets are `predictive`, `compact` and `diverse`. No reference is used, so `guarded` is empty.

The output directory contains `pareto.json` and `candidates.csv`. The JSON metadata contains all refit feature lists, counts aligned to `feature_names`, the ranked consensus panel, and the protected core. Mask hashes require the same input column order for comparison. Neither output contains outcome rows.

## Interpretation

The core is fixed **within one fit**. It must be recalculated for every new training sample. The in-search agreement compares a candidate to refitted elimination sets. It cannot establish reproducibility of the whole procedure. Estimate that separately from the feature names produced by complete fits on perturbed training samples. Compare with size-matched RFE, the initial ranked prefixes, and a random search using the same protected core, first generation and candidate sizes.

The score is for development. Refits use the whole training partition, including rows later used for internal score calculations. Evaluate the frozen selector and its downstream model on outer folds or held-out samples. The allowed development score difference is a selection preference and carries no guarantee for unseen data.
