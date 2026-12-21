# WrapEvoFS v2.2 experimental group-aware search

Available in the Python package from version 0.4.0. Call `run_adaptive_search`
explicitly to use the v2.2 research procedure. The standard pipeline and
the default CLI retain RFECV size guidance. See the self-contained
[synthetic example](../examples/toy_adaptive.py) for a small run.

```python
from wrapevofs import AdaptiveConfig, run_adaptive_search, paired_group_jaccard

fit = run_adaptive_search(X_train, y_train, config=AdaptiveConfig())
fit.save("results/development")
print(fit.mode, fit.selected_features)
print(fit.to_dict()["choices"]["predictive"])
# Repeat screening and fitting on a second training partition to assess agreement.
other = run_adaptive_search(X_other_train, y_other_train)
print(paired_group_jaccard(fit.selected_features, other.selected_features,
                           fit.grouped.grouping, other.grouped.grouping))
```

Supply a finite numeric DataFrame with unique nonempty string column names and an aligned classification Series. Impute, transform and screen using each outer training split only. Apply the fitted transformations to held-out rows. Fit on an appropriately sized screen since the correlation matrix requires quadratic memory. An upstream screen can remove entire interaction pairs. The selector cannot recover them.

## Default policy

1. Cluster screened predictors by complete linkage on one minus the absolute Spearman correlation. At a threshold of 0.90 every within-group pair must meet this threshold. Keep a medoid per group. Constants remain singletons.
2. Run 20 training-only 80% subsample elimination paths using 48-tree random forests. Form ranked prefixes of sizes 5 through 8. If fewer than 5 groups remain, use one feature from each. No RFECV count is required.
3. A fixed three-fold development score and the mean Jaccard similarity to the 20 refitted training subsets guide search. Among nondominated prefixes within 0.01 AUROC of the best, prefer higher agreement, lower redundancy and higher AUROC. Training agreement is an internal objective. Estimate reproducibility separately on independent refits.
4. If mean absolute pairwise correlation reaches 0.50, search single replacements for the most correlated pair and favor lower redundancy within tolerance. Otherwise, below 0.35 training agreement use variable-size NSGA-II with half the core protected. At or above 0.55 agreement and 0.90 AUROC retain the prefix. In remaining cases exchange one feature outside the protected core of four. All proposals compete against the prefix. Default search uses four individuals and three generations for each of five random seeds. These thresholds and budgets are exploratory.
5. Rescore the five retained slots under shared three-fold CV using 64-tree forests and random seed 342. Repeated masks remain in the bank. They can increase within-bank agreement. The reported representative maximizes mean Jaccard within 0.01 of the best rescored AUROC, with the existing deterministic tie rules. This tolerance applies only to the development bank. It gives no guarantee about performance on unseen samples.

## Which panel wins a tie?

Starting with version 0.4.1, the constrained rule forms each
Jaccard ratio from integer intersection and union counts. It compares the
exact arithmetic mean over other eligible runs. The audit stores a floating
representation. Equal means are resolved by higher development score,
smaller panel and stable mask hash, in that order. The lowest run ID is
used solely to label the source when equivalent records remain. A single
eligible run wins without a comparison. The legacy top-k rule is unchanged.

## Audit record

`adaptive.json` records training groups, refitted masks, initial prefixes, evaluated subsets, Pareto frontier, per-seed histories, five candidate slots, four locking decisions and the final selected feature names. Discovery hashes use the ordered representatives. Locking uses the full ordered screened columns. The four discovery objectives are AUROC, feature count, training agreement and redundancy. The representative can differ from every named Pareto choice because it uses a separate scoring pass. Preserve the original input column order for replay.

For exact agreement use set Jaccard on feature names. For paired group agreement a non-identical pair must co-cluster under both training partitions. Maximum one-to-one matching prevents double counting and unseen names can only match themselves. With m matches and panel sizes a and b, the ratio is m / (a + b − m). This conservative rule may coincide with exact Jaccard when few features co-occur across screens. Neither measure establishes causal or biological equivalence.
