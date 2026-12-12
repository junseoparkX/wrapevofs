# CLI and Python API

## WrapEvoFS v2.2 research track

For a 5–8 feature search with a protected core derived from repeated training refits,
see [compact consensus search](CONSENSUS_V2_2.md).

See [the four-objective Pareto search](PARETO_V2_2.md) for a standalone
training-only API and command. The existing pipeline and release number stay unchanged.

## CLI

```bash
wrapevofs run --help
wrapevofs --version
```

New methodological options:

- `--ga-search-mode` overrides the YAML mode with `standard`, `target`, `target_seeded` or `stable_core`.
- `--ga-fitness-mode`: legacy zero-truncated or recommended untruncated shifted-linear mode;
- `--locking-strategy`: legacy top-k or regret-constrained medoid;
- `--locking-tolerance-mode`: absolute, relative, best-run-SE-scaled, or the deprecated `one_se` alias;
- `--regret-tolerance`: nonnegative development-score tolerance;
- `--minimum-pool-size`: required eligible-pool size;
- `--unified-metric`: compatible metric applied across RFECV, GA, and locking.
- `--resume`: require matching atomic GA resume state; never silently restart.

Passing `--locking-strategy` enables locking. Locking executes only when `--run-ga` is also used because retained GA candidates are required. `--resume` also requires `--run-ga`.

## Python configuration

`PipelineConfig` contains `ga`, `locking`, and `scoring` sections. New fields are serializable through `PipelineConfig.from_dict`, `from_yaml`, and `to_dict`.

`WrapEvoPipeline.run_locking(prepared, first_stage, ga_results)` rescored retained masks on `prepared.X_train` and `prepared.y_train` only. The public `score_candidate_feature_sets` and `lock_representative_run` functions have no held-out arguments.

`validate_locking_artifact_directory(path)` checks required CSV/JSON fields, package/schema versions, selected-feature consistency, and strict selected eligibility.

The split helper rejects explicit feature selections containing the target or any
column listed in `drop_columns`. Check derived features and subject identifiers
separately before fitting.

## Experimental target-size search

The default `ga.search_mode` is `standard`. To try an experimental search, add
`search_mode: target_seeded` to the existing `ga` section of your YAML or set
the attribute on the pipeline configuration before fitting.

```python
from wrapevofs import PipelineConfig, WrapEvoPipeline

config = PipelineConfig.from_yaml("configs/recommended_regret_constrained.yaml")
config.ga.search_mode = "target_seeded"
pipeline = WrapEvoPipeline(config)
```

Both `target` and `target_seeded` draw random initial masks of exactly the
RFECV target size, ignoring `initial_off_ratio`. The seeded mode replaces one
slot in each run with the RFECV subset already fitted on development data.
With the standalone `run_genetic_rf` function, supply this subset through
`initial_features=target.selected_features_at_target` only in seeded mode.

For a child with m active bits out of p, mutation swaps a binomial number of
active and inactive pairs with parameters min(m, p−m) and `mutation_rate`.
It also attempts a single addition or deletion, each with probability
`mutation_rate / 2`. Invalid edits are skipped and empty children are repaired.
Crossover and the size penalty still allow final sizes to vary. Reusing the
same subset across runs can inflate overlap. Always compare against RFECV alone.
Changing the mode or the seed subset invalidates a saved checkpoint.

## Experimental stable-core search

`ga.search_mode: stable_core` protects features that recur across training
subsamples and evolves the remaining features. Use package version 0.4.0 or
later. Earlier versions can silently ignore new YAML fields. Run this example
from the repository root with the package installed. It uses synthetic data and a
[CPU configuration](../configs/experimental_stable_core.yaml).

```powershell
python -m wrapevofs.cli run --csv examples/sample_radiomics.csv --target MGMT_binary --drop-columns patient_id --config configs/experimental_stable_core.yaml --run-ga --out runs/stable_core_demo
```

Confirm that `ga/svm_l1/summary.json` in the output directory records
`metadata.search_mode` as `stable_core`. Use `--ga-search-mode target` and a
different output directory to compare against the target-size search.
The example uses SVM-L1 screening, RFECV to choose a size cap k of at most
four features and five GA runs of eight generations with
six candidates each. The GA uses two development folds. Candidate locking
uses three development folds. Both use a small 10-tree classifier for this
example. The stability calculation fits separate forests.

### Which features stay fixed?

After screening to p columns, the selector draws 24 stratified subsamples
without replacement. Each contains 75% of each training class, rounded down
with at least one row per class. Each balanced 64-tree forest ranks the
features by impurity importance and selects the top k with seeded random
tie breaks. All five runs share the resulting profile.

- `selection_counts` counts all top-k appearances. Dividing by the number of
  repeats gives each feature's frequency f, including zero-importance ties.
- `positive_selection_counts` counts top-k appearances with strictly positive
  importance. A core feature needs at least one such vote and a positive vote
  fraction at or above `stability_min_frequency` (0.5 here).
- Among eligible features, higher total counts take precedence, with ties
  resolved by name. At most `floor(k * stability_core_fraction)` features
  enter the core, here half of k. The core can be empty and is always empty
  for k = 1 or k = p.

Initial masks contain the core and enough additional features to reach k,
sampled without replacement with weights `0.25 + f`. Mutation acts on the
free coordinates, and crossover preserves the shared core. The search keeps
at least one free feature and caps each candidate at k.

### How do the objectives and final choice interact?

For a set S of m features, D is the mean Dice overlap with the subsample
top-k sets. The GA combines predictive score, size and stability into one
weighted objective. The example uses the following weights.

```text
D = 2 * sum(f[j] for j in S) / (m + k)
objective = development_AUROC - 0.015 * m/k - 0.10 * (1 - D)
```

Set `size_penalty_lambda` and `stability_weight` to finite nonnegative
values. Use `fitness_mode: untruncated_shifted_linear`. Each run keeps its
highest objective. During locking, `stable_core` uses the same development
folds and forest seed (`locking.random_state`) for all candidates so identical
masks receive identical scores. Other modes retain their run-specific forest
seeds. Locking rescores the five candidates using AUROC alone, retains those
within 0.01 of the best development score and selects the one with greatest
mean Jaccard similarity to its eligible peers.

Inspect `metadata.stability` in the GA summary for the frequencies and core,
`ga/svm_l1/history.csv` for each generation's expected Dice and both costs,
and `locking/svm_l1/locking_candidate_audit.csv` for the final decision.
To resume an interrupted run, repeat the same command with `--resume`.
The checkpoint fingerprint includes the GA settings and estimated profile.
Use a fresh output directory for changed settings or training inputs.

The profile measures frequency within the supplied training feature space.
Reusing a core can raise agreement between runs by construction. The development
score allowance provides no guarantee on unseen data. To measure stability,
refit screening, RFECV, the core and the GA inside each outer training split.
Compare selected names across splits and score predictions on held-out rows,
including RFECV alone and a size-matched random search as controls.

## Best-run-SE-scaled requirements

Best-run-SE-scaled eligibility requires at least two finite development-fold locking scores for the best run. If fold vectors are unavailable, the API raises an actionable error. It does not reconstruct folds from an SD or invent an SE. The `one_se` spelling is retained only as a compatibility alias; this mode is not the conventional paired one-standard-error rule.

For the recommended absolute regret-constrained medoid, the eligible pool is never expanded: the highest-scoring candidate guarantees a nonempty pool, and singleton pools are valid. The final deterministic tie path uses higher locking score, smaller feature count, and the stable hash of the canonical feature mask. Source run IDs remain provenance labels.

## Metric alignment

`scoring.unified_metric: macro_ovr_auroc` resolves to `roc_auc` for binary outcomes and `roc_auc_ovr` for multiclass outcomes. Without a unified metric, the pipeline preserves configured legacy objectives and emits a warning when active development-stage metrics differ.

## Optional multi-bank calibration (0.3.0)

```python
from wrapevofs import calibrate_tolerance, ToleranceCalibrationResult

# banks: mapping of unique string bank IDs to sequences of LockingCandidate.
fitted = calibrate_tolerance(banks, delta_grid=None, fold_ids=None)
```

This public library entry point accepts only development candidate summaries.
It does not run automatically in the pipeline or CLI. `delta_grid=None` searches
all observed within-bank score gaps; an explicit nonnegative finite grid must
include zero. `fold_ids` optionally labels the common ordered development splits.
The caller must use the same splits, score metric, orientation and fold order
for every candidate. Each score must equal its fold mean within `1e-12`.

`ToleranceCalibrationResult` contains `selected_delta`, a `curve` DataFrame,
`bank_results` mapping bank IDs to existing `LockingResult` audits, and
`metadata` with the baseline, SE filter, search settings and input fingerprint.
Freeze `selected_delta` and pass it as an absolute `LockingConfig.regret_tolerance`
to subsequent single-bank locking. Full rule and evidence limits:
[`TOLERANCE_CALIBRATION.md`](TOLERANCE_CALIBRATION.md).
