# Fixed-training comparisons in TCGA

See Figure 3, Supplementary Methods S1.23–S1.24 and Tables S37–S40. From the parent folder run `python -B stability/check.py` with the scientific dependencies installed. Assertions must be enabled. This command verifies anonymous training choices, overlap arithmetic and paired intervals from aggregate AUROC draws. It cannot recreate the patient splits, fit the forests or regenerate the patient resamples. Those stages require separate access to the underlying data. The archive includes neither predictions nor resampling indices.

## Decisions

The 30 fixed training conditions cross two repeats, five held-out folds and three screens. The original five-run bank has first seed 42. Twenty more banks in each condition have first seeds 10001, 10006, ..., 10096, each followed by four consecutive seeds. Each bank uses the same condition-specific grouped starting panel. Treat the extra 600 banks as repeated searches on the same training data.

- `choices.json` gives the panel size k, five development scores, local panel codes, pairwise distances and recorded choices. A code gives the first run with the same panel, counted from zero. Code 5 for the starting panel indicates that it did not occur among the five returns. Codes have no cross-bank meaning. The legacy field holds the previous run-vote choice. Eligibility includes all runs within 0.01 of the best score.
- All panels within a bank have the same size. Distance d equals k minus the intersection size, so Jaccard is (k−d)/(k+d). Observed d is 0, 1 or 2. For each eligible panel let c count identical eligible runs including itself and let a count eligible runs at distance one. Ranking exact mean overlap in these banks is equivalent to ranking 2(k+1)c + ka. The check compares these two rankings at the winning panel. Higher development score resolves exact ties between different panels here.
- `run` gives each eligible run one vote. `unique` counts each eligible panel once, `mode` maximizes eligible frequency and breaks a tie by score, `best` uses the highest score, and `start` retains the grouped starting set. The start code is recorded directly. The four candidate-based choices are replayed.
- `fixed_decisions.csv` covers the additional schedules. `opportunities.csv` separates one eligible panel (212), several without duplicate votes (237) and several with duplicates (151). Run voting differed from best in 153 banks, from unique in 86 (84 returns to best), from mode in 46 and from summed intersection in none. In one case it selected a less frequent panel than the mode. The equality to the intersection control is empirical. The script audit_votes.py in the parent folder gives a counterexample.
- `examples.csv` illustrates the numerical tie and the lower-frequency winner. Letters identify panels within examples. The tie correction changes none of the original 30 run-vote choices and one of the 600 additional choices (repeat 1, fold 1, Boruta-RF, first seed 10021). The selected run changes from 3 to 0. In fixed_decisions, diff_exact compares the previous and corrected choices.

## Agreement and AUROC

In `overlaps.csv`, seed comparisons hold the fold fixed and compare the 190 pairs of additional schedules. Fold comparisons hold the schedule fixed and compare the ten fold pairs per repeat and screen. Fixed value 0 in the latter denotes the paired control series. Divide each intersection by its union before averaging. Exact agreement means equality of intersection and union. `fixed_repeatability.csv` reports run voting by condition.

`corrected_screens.csv` includes the original schedule and the 20 additional schedules. Each AUROC is based on the pooled out-of-fold estimates for one repeat and screen. `corrected_summary.csv` averages only the additional schedules. The all row weights screens equally. The run_minus contrast subtracts each comparator from run voting. Minima, maxima and sign counts summarize schedule variation. These are descriptive quantities on reused partitions.

`draws.npz` stores 102 arrays of aggregate AUROCs. Entry 0 is the point estimate. Entries 1–2000 use aligned stratified participant bootstrap draws with predictors fixed. Keys have the form REPEAT_SCREEN_RULE for the average of 20 additional schedules at each draw. Prefix original_ selects the schedule starting at 42. Prefix control_ uses a control arm in place of a rule. Average over repeats and the specified screens within each draw, subtract the paired arm and take the 2.5th and 97.5th percentiles across the 2,000 differences. The intervals omit resampling of training sets and seed schedules.

`group_conditions.csv`, `group_by_foldset.csv`, `group_summary.csv` and `group_contrasts.csv` describe the grouping controls. Group is the starting panel. Raw_same_k uses the ungrouped ranking at the grouped size. Raw_native uses its own size. Group8 and raw8 fix the count at eight. After and before compare the corrected and historical choices for the schedule beginning at 10021. Contrasts use the first arm minus the second. The changed schedule has an equal-screen difference of +0.0002964. The change across 20 schedules is +0.0000148.

## Historical files

Use the corrected files for the reported estimates. The legacy files preserve earlier decision flags, repeatability, per-schedule results and summaries for comparison. Legacy run voting gave mean seed Jaccard 0.824346 and AUROC 0.825802. The corrected estimates are 0.824463 and 0.825817. The current offline replay verifies the corrected results and compares selections to the saved legacy codes. It does not emulate the old numerical summation across 630 banks.


For the matched 20 schedules, [coded feature memberships](../tcga_exchange/MEMBERSHIP.md) link selected panels across schedules and folds within each repeat and screen. This check is separate from comparisons using the five original seeds.
