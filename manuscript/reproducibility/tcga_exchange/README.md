# TCGA single and double exchanges at equal search budgets

## Check memberships across banks

The file membership.json links randomly coded features across schedules, folds and operators within each repeat and screen. Bank-local run indices retain their original meaning. Run `python -B check_membership.py` here to reconstruct all 69,000 intersections and unions and check the decision summaries. See [MEMBERSHIP.md](MEMBERSHIP.md) for the coding scheme and independent export instructions.

## Verify the reported summaries

From this directory run

```sh
python -B check_exchange.py
```

Python, NumPy and pandas suffice for the public checks. The study used Python 3.12.3, NumPy 2.5.1, pandas 3.0.3 and scikit-learn 1.9.0. Keep assertions enabled. The default command only reads files. Use `--write` to recreate the four derived CSV files in a working copy.

The public records support independent recalculation of eligibility, all four choices, repeatability, differences between rules, mean discrimination and paired percentile limits. The records exclude participant identifiers, labels, predictions, feature identities and raw matrices. Refitting forests and regenerating the bootstrap from individual predictions require the controlled study archive.

## Design

This retrospective analysis reuses 491 TCGA cases. Two repeats of five outer folds and three fixed training screens yield 30 matched conditions. The screens are L1 SVM, XGBoost and Boruta RF, capped at 100 eligible inputs. Within each condition, both operators share a grouped starting panel, four protected features and a common panel size. One condition has size six, six have size seven and 23 have size eight.

Each operator uses 20 disjoint schedules of five runs per condition, with consecutive seeds 10001 through 10100. Each run evaluates 12 distinct proposals in three generations of four and includes the unchanged start in the final choice. A proposal changes either one or two features simultaneously relative to the same start. The seed labels and evaluation counts match across arms. The search spaces and sampled trajectories differ. The original single-exchange banks were reused with exact tie handling. An extra schedule with seeds 42 through 46 was used only to verify prior results.

A common 64-tree, three-fold development score with seed 342 defines eligibility within 0.01 of the maximum. The four rules choose the eligible panel with the greatest sum of Jaccard similarities over eligible runs (`run`), the most frequent eligible panel (`mode`), the highest scoring panel (`best`) or the greatest sum of Jaccard similarities over distinct eligible panels (`unique`). A panel contributes its similarity to itself. Equal primary values are resolved by higher score, then smaller size and stable mask hash. Distinct panels never have equal development scores within these banks. The reference `start` always returns the original panel.

The primary descriptive comparison is `run` minus `mode` in the mean number of replacements within fixed inputs, separately for each operator. For a pair of equal-sized outputs the count is half the difference between union and intersection sizes. Each condition contributes 190 schedule pairs. Pairs share schedules, folds reuse participants and the 30 conditions are dependent. The count is a measure of panel turnover. It does not quantify assay cost or clinical benefit.

Held-out class probabilities come from 500-tree forests with matched model seeds. Macro one-versus-rest AUROC pools predictions from all five folds separately for each repeat, screen and schedule. The mean gives equal weight to all 120 pooled values. Participant bootstrap weights are shared between methods, screens, repeats and schedules and resampled within class with seed 20261211. Intervals are paired 2.5th and 97.5th percentiles over 2,000 draws, conditional on the fitted models. They provide no equivalence test.

## Public records

- `banks.json` contains 1,200 five-run banks. The field `first` is the first seed of the schedule. The fields `panel` and `selection` use zero-based indices of the first matching run within each bank. Indices have no meaning across banks. The matrix `distance` and vector `start_distance` count replacements.
- `pairs.csv` gives intersection and union sizes. For `seed` comparisons, `fixed` is the fold and `left` and `right` are schedule starts. For `fold` comparisons, `fixed` is the schedule start and the other indices are folds. Each operator and rule contributes 5,700 same-input and 1,200 across-fold pairs. Only Jaccard is used across folds, where panel sizes may differ.
- `oof.csv` gives one pooled macro AUROC for each combination of operator, rule, screen, repeat and schedule.
- `draws.npz` gives the mean observed AUROC followed by 2,000 paired bootstrap means for each operator and rule. `validation.json` records integrity hashes and controlled evaluation checks, including 24,012 reference values. Preserve byte content for checksum verification.
- `decisions.csv` counts banks, ties and disagreements. `frequency_tie` counts distinct panels tied for greatest eligible multiplicity. `jaccard_tie` counts distinct panels tied for highest run-weighted similarity. `ranks_differ` compares the complete ordering, including ties, against ordering by total intersection then multiplicity. `differs_intersection_then_count` compares only the selected panels.
- `conditions.csv` gives means across each condition's 190 schedule pairs.
- `summary.csv` reports mean replacements, exact agreement as a proportion, the two Jaccard means and mean AUROC. `run_minus`, `low` and `high` refer to run voting minus the row's rule in AUROC. Columns `n0` through `n4` give replacement histograms.
- `contrasts.csv` uses first minus second throughout. The limits apply to AUROC. The columns `fewer`, `equal` and `more` count conditions by the sign of the replacement difference.

## Controlled refitting

The three additional Python files document the cohort-specific procedure. They require the authorised Supplementary Method S1.22 study archive as the working directory, including its fixed splits, training inputs, earlier locks, reference scores, `group.py`, `choose.py`, `landscape.py`, `two_swap.py`, `evaluate_caps.py` and the study's WrapEvoFS 0.4.0 research environment. The separate single-exchange archive must contain the locked controls and checked exact-arithmetic implementation. The ordinary public verification above has no such dependency.

Set `SCRIPTS` to the directory holding these files, `WRAPEVOFS_SINGLE_ARCHIVE` to the corrected single-exchange archive and `WRAPEVOFS_OUTPUT` to a fresh private directory. Export both WRAPEVOFS variables. From the controlled archive run

```sh
umask 077
python -B "$SCRIPTS/train_exchange.py" 11
python -B "$SCRIPTS/export_exchange.py"
python -B "$SCRIPTS/evaluate_exchange.py" 11
```

Training seals the choices before new held-out evaluation. The scripts use caller-supplied paths in place of the study machine's settings. Source and lock hashes from a fresh run will therefore differ. Retain the private files in the approved environment. For an independent check of newly generated aggregate files, copy `check_exchange.py` into the new output's `public` subdirectory and run it with `--write`. Compare the four derived CSV files with the study results.

## Boruta-RF input order

For the 100-feature cap, the study runner used the selected rows of feature_table, sorted by ascending ranking with input order preserved within ties. The selector also returns selected_features in input order before ranking. Use the first 100 rows from the ordered table for the study analysis. From the parent directory run python -B screen_order/check_order.py to verify the archived prefixes in Table S48.
