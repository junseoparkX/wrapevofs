# WrapEvoFS v2.2 · Pareto search

This research API takes a prepared training partition. Keep all assessment rows out of the search. Split subjects before imputing, screening or generating a reference. Repeat those steps in each outer training partition. The existing packaged pipeline does not invoke this experimental API automatically.

## Run from the source checkout

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m wrapevofs.pareto_cli --csv train.csv --target label --drop-columns id --out results
```

Use UTF-8 CSV with unique headers, finite numeric predictors and a classification label. The optional `--reference-file` accepts names selected on the same training partition, one per line or as a JSON list in a .json file. Do not include outcomes or identifiers among the predictors. All configuration fields have CLI flags, for example `--min-size 2 --max-size 25 --band-min 5 --band-max 8`.

```python
from wrapevofs import ParetoConfig, run_pareto_search

# X_train is a DataFrame with string column names, y_train an aligned Series.
result = run_pareto_search(X_train, y_train, config=ParetoConfig())
for name, candidate in result.choices.items():
    if candidate is not None:
        print(name, candidate.features, candidate.score, candidate.stability, candidate.redundancy)
result.save("results")

# Optional post-search benchmark and fallback
compared = run_pareto_search(X_train, y_train, reference_features=rfecv_names)
print(compared.metadata["fallback"], compared.choices["guarded"])
```

## Search and reporting

NSGA-II ranks subsets by non-dominance and preserves diversity with crowding distance. Binary tournaments, uniform crossover, add, drop and swap mutations generate children. Parents and children compete for the next generation. Each distinct mask is evaluated once during evolution. Defaults use 16 candidates for 6 generations including initialization, up to 96 masks with sizes 1 to min(20, p). Ranked prefixes seed the reporting band. Other seeds cover the feasible size range and give every feature positive sampling weight. The reference is scored separately after the archive closes and has no effect on evolution.

| Objective | Direction | Training calculation |
|---|---|---|
| Prediction | Higher | Mean of 3 stratified validation AUROCs with 24-tree class-balanced random forests, macro one-vs-rest for multiclass |
| Size | Lower | Number of selected predictors |
| Stability proxy | Higher | Mean positive-importance selection frequency of the selected predictors |
| Redundancy | Lower | Mean absolute pairwise Spearman correlation, 0 for singletons and 1 for pairs involving a constant |

Each of 24 stratified subsamples uses 75% of each class, rounded down with at least one row, without replacement. Each 64-tree forest votes for up to ceil(0.2 p) positively important features. This fraction sets the voting depth independently of candidate size. The proxy reflects the input columns and forest importance bias. Estimate actual selection agreement by rerunning the complete selector on perturbed training samples and comparing feature names.

The archive contains every evaluated search candidate. Both Pareto fronts are recomputed across their entire eligible archive. These are sampled, approximate fronts. A band candidate may be dominated by a candidate outside the requested size range.

| Key | Decision |
|---|---|
| predictive | Highest CV AUROC on the global front |
| compact | Fewest features within 0.01 of the global best |
| stable | Highest stability proxy within 0.01 of the global best |
| diverse | Least redundancy within 0.01 of the global best |
| band | Highest stability proxy within 0.01 of the best AUROC on the 5–8 front |
| guarded | Highest stability proxy on the 5–8 front among strictly smaller subsets with at least the reference stability proxy and AUROC at least the reference minus 0.01. Otherwise return the reference |

Ties resolve by higher stability, less redundancy, higher score, smaller size and then mask hash. The band can be empty when the requested range is infeasible. In that case `band` is None. Without a reference `guarded` is None. The tolerance is an absolute AUROC difference, configurable via `regret_tolerance`. It is a development preference and cannot establish noninferiority.

`pareto.json` includes configuration, feature names, selection frequencies, archive, both fronts, choices, optional reference and history. `candidates.csv` keeps the reference as a separate row even when its mask was also discovered. Mask hashes require identical ordered input columns to be comparable. The training-only outputs omit participant rows and labels.

Selection frequencies and any earlier screening use the full supplied training partition. Development scores guide search and can be optimistic. Report performance from separate outer folds or a held-out test set after freezing the choice rule. Predefine a primary choice before looking at test outcomes.

Algorithm reference — [Deb, Pratap, Agarwal and Meyarivan (2002), NSGA-II](https://doi.org/10.1109/4235.996017).
