# Recovering the TCGA overlaps from coded panels

Run the following checks in `tcga_exchange`, with assertions enabled.

```sh
python -B check_membership.py
python -B check_exchange.py
```

The first command uses only the Python standard library. It reconstructs every intersection and union from feature sets. The second uses NumPy and pandas to check the decision counts, condition means, pooled AUROCs, paired contrasts and bootstrap summaries. Recreating individual predictions or fitting the TCGA models requires controlled access.

## How the records join

Row *i* of `membership.json` corresponds to row *i* of `banks.json`. The latter identifies the operator, repeat, fold, screen and first proposal seed. Each membership row gives one starting panel (`start`) and five output panels (`masks`) in run order. Every panel is a sorted list of distinct positive integers.

Feature codes are shared across both operators, all five folds and all 20 schedules **within one repeat and one screen**. Each of the six repeat-by-screen combinations has its own random assignment. Equal integers in different combinations carry no link. The `panel` field in `banks.json` instead gives positions within one five-run bank and cannot be used to match features between banks.

1. Derive panel equality, distances and distances to the shared start directly from membership. Check these against the bank records.
2. Compute eligibility from the five development scores. Reconstruct the run-weighted similarity, frequency, highest-score and distinct-panel decisions with exact rational Jaccard sums. In these banks distinct panels always have distinct development scores. The verifier checks this before resolving ties by score.
3. Construct every comparison key independently. At fixed fold, compare the 20 schedules in 190 pairs. At fixed schedule, compare the five folds in 10 pairs. Repeat for two operators, five rules including the fixed start, two repeats and three screens. This gives 57,000 schedule pairs and 12,000 fold pairs.
4. Check both set cardinalities in each row of `pairs.csv`. Compute the mean replacements, exact proportions, replacement distributions and two Jaccard means for all ten operator-by-rule summaries in `summary.csv`. When panel sizes vary across folds, only Jaccard similarity enters these summaries.

## Export and provenance

For this release the exporter checked both training locks, reconstructed all 69,000 overlaps from the controlled feature sets, generated fresh integer assignments and repeated all checks on the coded records. Both training locks were checked again before writing. The export contains the six lists per bank only. It excludes feature identities, codebooks, participants, labels, predictions and fitted models.

Only holders of both authorised training archives need the exporter. From this directory, set `WRAPEVOFS_SINGLE_ARCHIVE` to the directory containing `control_lock.json` and `control_private/`, and `WRAPEVOFS_OUTPUT` to the directory containing `protocol.json`, `decision_lock.json` and `private/` for the paired comparison. The supplied `banks.json`, `pairs.csv` and `summary.csv` are the references. Choose a fresh private destination.

```sh
umask 077
python -B export_membership.py --single "$WRAPEVOFS_SINGLE_ARCHIVE" --double "$WRAPEVOFS_OUTPUT" --out "$WRAPEVOFS_OUTPUT/new_membership.json"
```

The exporter creates a new random codebook in memory on each invocation and discards it at exit. Byte-level differences between exports are expected. Compare reconstructed intersections, unions and decisions. The public check does not depend on access to either archive.

