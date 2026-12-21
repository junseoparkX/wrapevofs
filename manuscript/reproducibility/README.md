# WrapEvoFS computational supplement

This research archive contains a corrected study implementation, aggregate checks and runnable examples. All checks run offline. The optional GSE7390 refit starts with an explicit public GEO download. It contains no individual participant measurements, predictions, patient identifiers or fitted classifiers. Figures use aggregate results and previously reported feature summaries. The human-study replay files replace panel membership with local codes.

## Choose the task and environment

Work from the extracted WrapEvoFS_review directory. Keep the three environments separate. Use CPython 3.12.3 with assertions enabled.

| Task | Inputs and environment | Run and verify |
| --- | --- | --- |
| Check published estimates offline | Included summaries and coded memberships. Install requirements.txt, which records the original reference environment. | Run review.py check, check_ready.py and priority/check.py as below. No raw cohort data are required. |
| Refit public TRANSBIG models | Install requirements-transbig.txt in a fresh Linux environment. The reported refit used SciPy 1.18.1 and joblib 1.6.0. Download the public GEO matrix and dictionary with cohort/prepare_gse7390.py. | Follow [cohort/README.md](cohort/README.md) for preparation, fitting, separate evaluation and verification. See [priority/README.md](priority/README.md) for the additional rules. Keep individual outputs private. |
| Refit TCGA models with authorisation | Use the archived partitions, matrices, training records, S1.22 research modules and environment. Regenerating all screens requires XGBoost and Boruta in addition to scikit-learn. | Follow [Controlled refitting](tcga_exchange/README.md#controlled-refitting). Preserve ordered columns and the rank tie rule. Verify the three screens in all ten splits before aggregating. |

    python -m pip install -r requirements-transbig.txt

The command above applies only to the public refit. In a separate authorised TCGA run, verify an exported banks file in the same format as tcga_exchange/banks.json with the following command. A missing optional screen invalidates the comparison. The check covers the complete set of 1,200 records. It cannot verify raw matrix contents.

    python -B check_ready.py --banks ../my_export/banks.json

### Construct the initial panel

For p ranked group representatives, evaluate every prefix from min(5,p) to min(8,p). With four, evaluate four alone. With six, evaluate five and six. With at least eight, evaluate five through eight. Keep the nondominated candidates within 0.01 of the highest mean development AUROC and favour higher agreement then lower redundancy. Save effective_band and core_features from grouped metadata. Ordinary protection covers at most four and at most one fewer than the lower limit. If five are required and unavailable, redesign. If the panel already contains all representatives, no exchange is possible. TRANSBIG specifies eight with four protected. See Method S1.25.

### Apply a decision

Declare the target, fitting seeds, minimum and ranking before examining outcomes. Use the mean over prespecified sets for repeated operation with fresh seeds. Use the fixed target for one designated set. In the TRANSBIG illustration, the hold interval is [0.878, 0.880]. The voting mean of 0.880215 supports refitting for independent validation. Set 1 gives 0.875466 and all three procedures fail. Redesign without switching sets.

- For Table S46 only, priority/target.py creates a decision. The --decision option of cohort/freeze.py checks it and the original TRANSBIG input.npz. A hold or redesign blocks fitting. See [priority/README.md](priority/README.md).
- The --procedure option of cohort/freeze.py demonstrates fitting a named procedure separately. It makes no eligibility decision.
- For another study, cohort/choose_new.py compares development summaries. Its output cannot be used as a TRANSBIG decision file. It fits no model.

### Supply summaries from a new study

Use [cohort/example_summary.csv](cohort/example_summary.csv) as a synthetic example. Each row combines the same five folds within one repeat and one planned seed set. Provide exactly repeats 1 and 2 for each listed set. Keep unrounded estimates. Only voting varies across sets within a repeat. Use identical folds, preprocessing rules, starting panels and fixed comparators.

| Columns | Meaning |
| --- | --- |
| repeat, set_id | Repeat number and a stable set identifier linked to the recorded proposal seeds |
| start_auroc, run_auroc, rfe_auroc | AUROC calculated from pooled out-of-fold predictions within this repeat for the initial panel, run vote and matched RF-RFE |
| start_J, run_J, rfe_J | Mean Jaccard similarity over the ten pairs of final fold panels for each procedure, as a fraction or decimal |

    python -B cohort/choose_new.py cohort/example_summary.csv --target mean --sets A B --minimum 0.879 --ranking guarded

For a planned fixed analysis, supply a file with only the designated rows. For example, copy the header and the first two rows to fixed.csv to run the following illustration.

    python -B cohort/choose_new.py fixed.csv --target fixed --sets A --minimum 0.879 --ranking guarded

The first illustration selects voting and the second leads to redesign. The adapter averages AUROCs over repeats and declared sets and averages fold Jaccards separately by repeat. It calls procedure.choose(values, repeats, minimum) with Decimal AUROCs and two dictionaries of exact fractions keyed by start, run and rfe. The 0.001 margin is illustrative. Among passing procedures, highest maximises mean fold agreement. When the start passes, guarded requires a gain of at least 0.01 in each repeat to replace it. With no pass, defer for any hold and otherwise redesign. For a new study, develop a separate refit plan and preserve the protocol and input order before independent evaluation.

## Offline checks

Extract the archive. Work from WrapEvoFS_review with assertions enabled. Create and activate a fresh CPython 3.12 environment, then run these commands. No separate installation of WrapEvoFS is needed.

    python -m pip install -r requirements.txt
    python -B review.py check
    python -B check_ready.py
    python -B priority/check.py
    python -B replay_decisions.py
    python -B replay_folds.py
    python -B audit_votes.py
    python -B stability/check.py
    python -B check_decisions.py
    python -B check_search.py
    python -B search_budget/check_budget.py
    python -B review.py test

Dependencies can be installed from a local wheel cache or package index. The checks then run offline. The original reference pins target CPython 3.12.3 on Windows x86-64. Revision checks ran on Linux with CPython 3.12.3, NumPy 2.5.1, pandas 3.0.3, SciPy 1.18.1, scikit-learn 1.9.0, joblib 1.6.0 and pytest 9.0.2. Numerical libraries and platforms can affect rankings, forest fits and borderline decisions. Preserve the original ZIP. Choose fresh output folders outside frozen/.

## From one decision to repeated searches

For one five-run decision, see panel_example.py. To vary only the proposals on a fixed training input, follow [the repeated-search example](REPEAT_SEARCH.md). Give each new search a fresh output directory. For `--check`, reuse the directory of the search you want to verify. The CSV example takes development data only.

    python -B repeat_search.py --out ../example_single
    python -B repeat_search.py --operator double --out ../example_double
    python -B repeat_search.py --check --out ../example_single
    python -B repeat_search.py --csv development.csv --out ../my_single

Only the proposal seeds change across the 20 seed sets. The screen, groups, initial panel, protected features, folds and model seeds stay fixed. Each set of five runs yields one candidate bank. Each of the four rules selects one panel per bank. The script then compares those selections across 190 overlapping pairs of banks per rule.

## What the aggregate records verify

    python -B audit_tolerance.py
    python -B tcga_exchange/check_membership.py

The first check enumerates all score gaps for the 42 original TCGA and AMP-AD banks. The second reconstructs all 57,000 schedule and 12,000 fold comparisons from [coded membership](tcga_exchange/MEMBERSHIP.md). The codes link features within each TCGA repeat and screen only. They do not expose feature names, observations or trained models. These checks cover selection and overlap. Reconstructing TCGA fits also requires the authorised source matrices and archived training inputs. The public GSE7390 refit has a separate route in [cohort](cohort/README.md).

## Repeated searches and the independent cohort

Run the following extra checks from the respective folders. Each command is independent. The checks use aggregate data and require no network access.

    (cd stability && python -B check_impact.py)
    (cd tcga_exchange && python -B check_exchange.py)
    (cd cohort && python -B check.py results && python -B geometry.py results)

The stability audit reproduces the 5,700 single-exchange pairs per rule, the distinction between frequency and similarity ties in Table S38 and the rare winner in Supplementary Method S1.26. Its JSON output is saved as stability/impact.json. tcga_exchange contains the equal-budget TCGA comparison, with the two operator-specific banks for each schedule. cohort contains the GSE7390 cross-validation and hospital analyses. See their README files for assumptions, input requirements, data dictionaries and refitting commands. Earlier exchange_distance results use the original schedule and address a different question. In GSE7390 we specified both exchange operators and used eight probe ranks per model. Computing those ranks requires all 22,283 probe sets for each sample. The comparison evaluates the two fixed operators.

Figure 3 uses the single-exchange stability records together with both new comparisons. Figure S35 uses the repeated CV and hospital-holdout results from GSE7390. In figure_source use the commands in its README to render either figure.

## Frequency ties and seed-set sensitivity

Run `python -B check_decisions.py` for Supplementary Method S1.29 and Table S45. The script uses the Python standard library. Add `--json` to print all estimates in [decision_checks.json](decision_checks.json). The **Decision checks** sheet in Supplementary file 2 lists the same results. This post hoc analysis reuses single-exchange searches with fixed training samples. It does not refit any models.

The inputs are tcga_exchange/banks.json and tcga_exchange/membership.json for TCGA, and cohort/results/bank_audit.json for TRANSBIG (GSE7390). The script reconstructs the decisions from all five development scores and within-bank replacement distances. For the two original rules, it checks the saved winners and verifies their mean replacement counts against tcga_exchange/summary.csv and cohort/results/summary.csv.

The arrays of totals and means follow the order below.

1. `mode` selects a most frequent eligible panel, breaking frequency ties by higher development AUROC.
2. `tie` restricts the choice to the most frequent eligible panels and breaks frequency ties by greatest mean Jaccard similarity to the other eligible runs, including repeated runs. Higher development AUROC resolves any remaining tie.
3. `run` maximises that same mean similarity over all eligible panels and then favours higher development AUROC.

The tolerance for eligibility is 0.01 in development AUROC. Similarity comparisons use exact fractions. No two distinct winners remained tied after comparing scores. The checker verifies the less frequent winner condition in Supplementary Method S1.26. In GSE7390 the recorded distance matrix identifies the restricted winner before the checker retrieves its membership from a matching saved choice.

The three designs are `TCGA` (30 training conditions), `cv` (10 TRANSBIG splits) and `site` (five TRANSBIG hospital holdouts). Within each condition, all rules use the same 190 overlapping pairs of seed sets. The field `different_selections` counts banks in which two rules chose different panels. The field `equal_pairs` counts pairs with equal replacement counts under the mode and run rules. The field `tie_contribution` divides the net reduction in total replacements from mode to tie by the net reduction from mode to run. This descriptive fraction depends on the order of comparison.

In TCGA the frequency rule and run voting chose different panels in 46 of 600 single-exchange banks. In 44 of these 46 banks, each eligible panel appeared once (Table S38). Table S45 counts replacements across 5,700 pairs of banks. Resolving frequency ties by overlap accounted for 203 of the 212 fewer replacements across those pairs.

In `leave_one_seed_set_out`, the key is the first seed of a five-seed set. Each value is the difference in mean replacements (run minus mode) after dropping that set from every condition, leaving 171 pairs per condition. The minimum and maximum describe sensitivity to seed choice. They are not confidence limits.

## How to reproduce each result

| Command or directory | Evidence produced | Additional input |
| --- | --- | --- |
| review.py check | File hashes, all 240 choices in 60 synthetic banks, two summaries and 84 paired contrasts from 600 outcome rows | None |
| replay_decisions.py and audit_votes.py | Representative decisions, duplicate effects and subset counts in 42 TCGA and AMP-AD banks and 12 fixed-screen banks | None |
| replay_folds.py | All 168 saved choices and 336 bank-by-rule summaries from 504 omissions and 4,536 ordered reweightings | None |
| stability/check.py | Original 30 and additional 600 TCGA banks, Figure 3, Tables S37–S38 and S40, 28,500 seed and 6,720 fold pairs, paired intervals from aggregate draws | None |
| check_decisions.py | Table S45, comparison of three single-exchange rules and 20 matched seed-set omissions for each design | None |
| replay_folds.py and replay_decisions.py | Table S39 conditional retention, including 39/54 three-run and 27/31 four-run subsets for seven departures from the best score | None |
| check_search.py and search_budget/check_budget.py | Aggregate search schedules, coverage, exchange comparisons and budgets | None |
| panel_example.py | One list of synthetic predictors, its selection record and independent test score | None |
| review.py smoke | Fresh additive replicate 10, all ten study arms trained and scored | None |
| review.py test | Study and selected package tests including the exact-comparison regression tests | None |
| null/README.md | 24 independent no-signal training and test experiments, with checks against seven summaries | None |
| [expression/README.md](expression/README.md) | Table 2 and S47. Size-only control (Independent row 54), three conditional draws (rows 55 and 83–85), GPL96 annotations and refit frequencies. | None for aggregate checks. Four public source archives for refitting. |
| figure_source/README.md | Main Figures 1–7 and 12 supplementary figures from the supplied values | Plotting dependencies |
| check_protocol.py | Table S46, refit sizes, feasibility, budgets, expression controls and S31 aggregate checks | None |
| interactions/replay.py | Regenerate the four synthetic scenarios in Figure S31 or check archived scores | None |

The human-study checks operate on aggregate records. Recreating the original cohort screens, training splits, biological feature identities, patient scoring and resampling requires separate authorized access. The fixed-screen results and other analyses without training entry points are supplied for aggregate inspection only. Synthetic demonstrations cannot establish clinical validity.

## A single panel before testing

Reserve the final evaluation samples. Before comparing procedures, specify the minimum acceptable AUROC, how to handle uncertainty near that threshold and how to rank qualifying procedures. Repeat preprocessing and screening within each training split, using the same development splits for every procedure.

The worked example in Table S46 uses the TRANSBIG results as fixed estimates. A laboratory might require AUROC more than 0.001 above its minimum, deferring decisions within 0.001 on either side. At a minimum of 0.875 all three procedures pass. RF-RFE leads on average, but its advantage over the initial panel is +0.0300 in repeat 1 and −0.0037 in repeat 2. Requiring a gain of at least 0.01 in each repeat to replace a passing initial panel retains that panel. These examples use a mean target. At 0.879 only voting passes on average. With the first set fixed, all three fail and the decision is redesign. At 0.880 defer under the mean target and redesign under the fixed target. Specify the criterion before assessment. Follow priority/README.md for the complete example and guarded refit.

    python -B check_protocol.py
    python -B cohort/procedure.py
    python -B cohort/freeze.py --procedure run --out ../locked_example

The last command trains a single synthetic example using proposal seeds 10001 through 10005. Select the procedure and seed set in advance. The 20-bank average is a property of the procedure. It does not give an individual panel's AUROC. See [cohort](cohort/README.md) for the other choices and input format.

In vote_audit.csv, indices 1 and 5 in the original TCGA and AMP-AD series have a single eligible panel with one and five eligible runs, respectively. The additive panel_example.py demonstration has two distinct eligible panels with multiplicities four and one.

The estimated AUROCs were 0.87716 for the initial panel, 0.88022 for voting and 0.87751 for RF-RFE. The estimated difference for voting minus the initial panel was +0.003058 (95% interval conditional on the fitted models, −0.001595 to +0.008944). This interval alone cannot establish whether either procedure meets the threshold. See the `cv`, `single` rows in [cohort/results/summary.csv](cohort/results/summary.csv) and the Decision guide in Supplementary file 2.

This choice across splits is separate from the adaptive policy within one training fit. Fit the chosen procedure on all development samples and freeze it before final evaluation (Supplementary Method S1.25).

For the synthetic example, use `--rule start` to keep the grouped initial panel. Use `--rule vote` to select a representative from five search runs. The command below illustrates the second policy. Do not select a policy from its test result.

    python -B panel_example.py --rule vote --out demo
    python -B review.py smoke --out smoke_results

The panel example first records the policy, ANOVA top-60 screen, five-to-eight-variable band, search seed 42 and tolerance 0.01 in plan.json. It screens 1,000 raw variables on all 240 development observations of additive replicate 10. The decision record saves the screened names, representatives, grouped start, five returned panels, development fold scores, eligibility, multiplicities and selected runs. Panel codes [0, 1, 0, 0, 0] give an eligible tally of four to one. The constrained rule selects run 0. With --rule start the five runs are skipped.

The ordered panel.csv contains x0180, x0160, x0444, x0186, x0581, x0691, x0823 and x0181. The script seals the plan, decision record and list in locked.json. It fits the final 500-tree forest on the complete development set, generates an independent test set of 600, verifies the sealed files and writes evaluation.json. Both policies happen to give these eight variables and AUROC 0.634785 in this example. Prediction needs only the eight raw inputs in that order. By contrast, the expression benchmarks require whole profiles to construct within-sample ranks. An average over TCGA screens and repeats characterizes a collection of fits. It does not identify a single panel for further measurement.

## Recorded choices and numerical provenance

The original study snapshot carried the version 0.3.0. The bundled source is labelled 0.3.0+exact1 to distinguish it from the unmodified snapshot and the separately tested 0.4.1 package. Public version 0.4.0 predates the correction. The constrained lock now compares mean Jaccard similarities exactly as rational numbers. Score, panel size and the stable mask hash resolve remaining ties, with a common treatment of repeated masks. Eligibility and measurement of the development-score gap remain floating point. The historical top-k comparators retain their original summation convention.

The corrected locking code matches the separate 0.4.1 package. See software/locking.patch and software/tests/test_exact_locking.py. The two code distributions have separate test suites. This ZIP contains only the study snapshot and selected tests.

The file development_folds.json adds three development scores per run, four actually saved run choices and the original within-bank order of summation for the historical controls. The order is a permutation of run positions. No mask hashes or predictor identities are required. The fold replay verifies mean scores against candidate_overlap.json, repeats each selection with each of three folds omitted, then evaluates all 27 ordered draws of three folds with replacement. The computation expands the fold counts in index order. Each pair of indices refers to a run and a fold within that run. Retention compares panel codes, so two identical panels count as the same choice. The excess flag requires a gap greater than 0.01 plus a numerical margin of 1e-12. The supplied reweighting.csv preserves the original bank-level frequencies. No model is refitted during these checks.

See stability/README.md for the 20 additional schedules in each TCGA condition, including the one corrected choice, grouping controls and data dictionary. The reference figures and text use corrected estimates. Legacy summaries are retained to quantify the difference.

## Simulation commands

- `check` verifies file hashes, recomputes all 240 representative decisions from stored training scores and recalculates both summary tables and all 84 paired bootstrap comparisons from 600 stored outcome rows.
- `smoke` fits every selection arm for fresh additive replicate 10, checks the screened columns, proposals' selected masks, scores and final choices, saves the masks before opening the artificial test sample, fits the final classifiers and checks all ten metric rows. The bootstrap tables checked at startup concern the full benchmark.
- `test` runs selected upstream unit tests and the review-specific tests, including an independent check of 80 score-cell distances against linear programs.
- `audit` computes the effect of the eligibility threshold and score perturbations using training bank entries only. The checksum and summary checks at startup also read the archived aggregate tables. Test outcomes never enter a lock.
- `rescore` uses the frozen masks to regenerate the data and train final predictors without rerunning selection. `refit` also reruns training selection. Each is single-process. Larger runs involve thousands of forests. Use the smoke test first.

## Reproduce batches

```sh
python -B review.py audit --out lock_analysis
python -B review.py rescore --block fresh --out fresh_scores
python -B review.py refit --block fresh --out fresh_refits
python -B review.py refit --block replay --out prior_refits
python -B review.py refit --ids 10 19 --scenario correlated_interaction --out pair_example
```

The default block is all 60 conditions. Four scenarios share random draws within each replicate. The replay block, IDs 5–9, reuses previously investigated simulations. Fresh IDs 10–19 were reserved for the follow-up. Each block stays separate in summaries. The primary conditional comparator is `matched_0`. The other two random schedules assess sensitivity. They are not additional independent experiments.

### Data-generating process and arms

Each draw has 1,000 normally distributed predictors before adding proxies. Ten independent predictors generate the outcome. The additive signal is an alternating signed sum. The interaction signal retains the first six terms and adds √2 times the difference of two products of disjoint pairs drawn from the remaining four. Both latent signals have variance 10. Divide by √10, add independent standard normal noise and threshold at zero. In the correlated scenarios, replace 30 nulls with three noisy proxies per true predictor at correlation 0.95. Names and positions are shuffled. Training and test samples contain 240 and 600 independent observations. Their layout is shared within each replicate. SeedSequence uses 20261211 and the replicate ID. A training-only univariate F screen retains 60 columns.

The grouped prefix and adaptive search use the included default configuration. RFECV uses 64 trees, a minimum of five predictors, step five and three stratified shuffled folds with seed 42. `top_k` and `random_k` use the cardinality of the adaptive training choice. The ten arms include these five selections, three conditional uniform controls, the full 60-column screen and a ten-cause oracle for orientation.

Conditional-control proposals were sampled in the original study with the search mode, initial proposals, per-run lengths, feature counts and repeat-use pattern held fixed. This supplement supplies the exact schedules as integer positions in the ordered representatives for each training condition. The control refit reads those schedules and repeats scoring, selection within each run and final locking. It does not resample controls or choose a favourable random seed. The adaptive arm performs its own search. Fold scores, archived training choices and output metrics are used for verification only. Artificial outcomes from the test split enter the final evaluation after the masks are written to disk and hashed. The final classifiers are balanced random forests with 500 trees, maximum depth 12, minimum leaf size two and seed 51100.

Direct hits count selected generating predictors. Group hits count distinct true predictors recovered either directly or through any proxy. Pair hits count interaction terms recovered in full, with the analogous group relaxation. Empty pair columns indicate that the outcome has no interaction terms. For paired estimates, subtract the comparator's metric within each condition and average across the four scenarios per replicate. Resample those replicate means 5,000 times with replacement using seed 42. The reported bounds are the 2.5th and 97.5th percentiles. Small block sizes warrant caution.

### Training-score sensitivity

The four package rules select the highest score, the medoid among the highest three run slots, the full-bank medoid, or the medoid within 0.01 of the highest score. The reference lock retains repeated masks as repeated votes. The fifth audit rule counts each mask once in the constrained pool. The exact score-sensitivity calculation treats identical masks as sharing one score, examines all strict orders of distinct scores in [0, 1], and enumerates all nonempty eligible prefixes for constrained rules. Jaccard centrality uses rational arithmetic to preserve ties, then prefers higher scores. A flag records disagreement with the package choice. Every stored package winner is checked independently.

`thresholds.csv` reports half-open intervals [start, stop) for the absolute gap tolerance, conditional on fixed scores and candidate masks. `radius.csv` varies scores at a fixed tolerance. Radius is the infimum of the largest absolute score change required to switch the selected feature set. Strictly smaller perturbations cannot change the selection under these assumptions. The infimum itself need not be attainable. Infinite radius means the choice is fixed over all strict orders of distinct scores. A zero-based mask index identifies the first run containing a given set. Sensitivity concerns training decisions only. It cannot establish external predictive accuracy, biological validity or stability under sample replacement.

In the fresh block, compare equal-size ANOVA (top_k) and the starting panel (group_seed) in frozen/contrasts.csv. Precision divides hits by the number of variables selected in that fit. Direct hits require the generating variable itself. A group hit credits a generating variable or any proxy in its simulated group, at most once per group. Recall divides by ten. The fresh precision differences against ANOVA were −0.01384 for direct hits and +0.03185 for group hits. These conditional definitions do not establish biological equivalence.

### Contents and rights

- software/ contains WrapEvoFS sources and selected tests. See software/LICENSE for the BSD 3-Clause terms and software/CITATION.cff for attribution.
- review.py, simulation.py, sensitivity.py and test_review.py implement the synthetic checks. The frozen directory contains synthetic masks, control schedules and results. No blanket licence is asserted for the additional study materials or manuscript.
- SHA256.json records hashes of the other supplied files. The manifest checks local integrity and does not authenticate the authors.

## Replaying the representative choices in the human studies

Run `python -B replay_decisions.py` in the extracted directory. This part uses the Python standard library. The JSON file contains only five development scores, panel sizes, within-bank panel codes, pairwise intersection and union counts and the locked code. Codes start at zero and are local to each bank. A repeated code denotes the same variable set. Codes cannot be linked across banks. The first group comprises 30 TCGA and 12 AMP-AD banks. The second has 12 further banks from fixed first screens. No feature identities or individual outcomes are needed for these checks.

The program selects the most central eligible panel with one vote per run and then one vote per distinct panel. It also checks all three- and four-run subsets in which the original panel remains available. Distinct panels in these data have distinct scores. The program checks this condition before using the score to break a tie in mean overlap. This audit reconstructs choices conditional on recorded scores. It does not refit the human models.

## Fixed-screen aggregate tables

The fixed_screens directory contains the results underlying Table 3, Figure S32 and Tables S34–S36. ADNI and CGGA each have three screens. VGH_full and VGH_stable use the same test participants with the full and filtered inputs. The equal_mean rows weight the three screens equally. Differences subtract the reference AUROC from the adaptive AUROC. The low and high columns contain nominal paired 95% percentile limits. Files with an rfe suffix use the size-matched random forest elimination control. The development and decision_sensitivity files describe within-training choices. The runs file describes each of the five runs, including duplicates. Interpret these contrasts conditionally on the existing screens and partitions.

## TCGA search budgets

The search_budget directory contains Figure 5 source data and a standard-library verification script. Run python search_budget/check_budget.py from the root of this archive.

## TCGA sensitivity analyses (Supplementary Methods S1.21 and S1.22)

Check the aggregate results with python -B check_search.py. For the separate exchange operators, put software/src on PYTHONPATH and run python -B exchange_distance/two_swap.py. For figure reproduction follow figure_source/README.md.

The screen_sensitivity directory contains the four original schedules in summary.csv and paired_differences.csv, and three additional schedules in extended_summary.csv and extended_differences.csv. The figure shows only XGBoost. The equal_mean rows give the average across three screens. A cap limits the number of eligible features retained. It does not guarantee that the screen supplied that many. Coverage counts the union of visits in five runs. Reported estimates of computing time include reused scores and should not be treated as independent timing benchmarks.

The exchange_distance directory contains summary.csv, paired.csv, folds.csv and repeats.csv. In paired.csv, vs_random compares GA with uniform search under the same exchange rule, while vs_single compares double or mixed with single exchanges under the same search strategy. The unqualified budget labels refer to single exchanges. The unchanged, one and two columns count final panels by the number of features replaced.

All contrasts subtract the reference from the named method. The same 491 participants contributed to each analysis. The intervals are conditional on the fitted models and observed seeds. The aggregate checks do not reproduce training, participant resampling or the original screen rankings. Those require access to separate study data. No individual predictions or feature identities are included in these additions.

## Checking the two voting rules

Run python -B audit_votes.py from this directory. It reads candidate_overlap.json and checks all 54 records in vote_audit.csv. Within each group the index starts at 1. A panel code is the zero-based position of the first run returning that panel. Codes are local to a single condition. For TCGA, the condition gives the repeat, outer fold and screen. For AMP-AD it gives the held-out centre and screen. The first 42 conditions correspond to the Locking sheet in Supplementary file 2. Peer J averages over all other distinct panels. Vote J averages over the other eligible run slots, including duplicates. Empty entries have no comparison partner.

The intersection control sums the raw sizes of intersections with other eligible runs, resolving ties by the same development score. It chooses the same panel in these 54 banks. The script also generates a synthetic counterexample where intersection counts and Jaccard select different panels.

In TCGA repeat 1, fold 3, XGBoost, panel 1 is the grouped starting set. It occurs four times and shares seven of eight variables with panel 0. All five qualify. Across other eligible runs panel 1 has mean similarity (3 + 7/9)/4 and panel 0 has 7/9. With one vote per panel both have 7/9, so the higher score of panel 0 decides the tie.

The post hoc tcga_vote_comparison.csv reports each repeat and the equal mean over the two repeats. For each of the 30 fixed training conditions we retained the original screen and five outputs. In the three banks where removing duplicate votes changed the choice, the unique-panel rule selected the highest-scoring panel. We fitted the same 500-tree forest for each selected panel, using the split-specific seed in Supplementary Method S1.9. For each screen and repeat the out-of-fold AUROC is the macro average of the four one-versus-rest AUROCs. The bootstrap bounds refer to the difference in AUROC between run voting and each row. The same 2,000 stratified participant draws were used across screens and repeats, with models fixed. Mean Jaccard uses ten fold pairs per repeat and screen. Recomputing these outcomes requires the controlled participant matrices. The voting audit needs only the aggregate file.

## Applying the rule

From this directory run python -B check_application.py after the quick start. This checks the two direct comparisons with the grouped start in Hatzis, the pair partition in Table S45E, the thresholds in S46C and the ordered input in S48. Figure S36 also uses the decision records from priority/results/decisions.json. Supplementary file 2 gives the two repeats per seed set on the Decision guide sheet.

Run python -B pair_decomposition.py here to obtain the replacement totals from coded memberships. M ranks eligible panels by frequency then score. J inserts total Jaccard overlap before score. V uses overlap then score. The supplied choices are unique at those keys. Repeated copies contribute separately to overlap. For each training condition compare all pairs of 20 banks. A pair enters the changed group if M and J disagree on retaining the initial panel in at least one bank. Subtract J replacements from M replacements in each group. A zero total allows offsetting differences. These are dependent, post hoc partitions. The script checks the original choices and totals as well as the partition identity.

## Single-exchange comparison and fixed-seed decision

Read priority/README.md for Tables S46D and S49–S50. From the root directory, run python -B priority/check.py to check the preserved evaluation scripts, both targets, aggregate AUROC draws, choices and annotation counts. Use priority/demo.py with a new output directory to compare the grouped start with automatic selection. The original cohort/procedure.py reproduces the mean policy. Use priority/target.py for a decision file and cohort/freeze.py --decision for the specific worked refit. Its alternative --procedure flag demonstrates fitting alone.
