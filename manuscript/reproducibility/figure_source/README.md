# WrapEvoFS figure data and plotting scripts

Use Python 3.12 with the versions in requirements.txt. From this directory run

    python -m pip install -r requirements.txt
    python agreement.py
    python redraw.py
    python supplement.py

Figure_1.svg is the editable workflow schematic. Open it in a vector editor. The three Python scripts generate Figure 2, Figures 3–7 and the 11 supplementary figures listed below, respectively. To rebuild one figure use `python redraw.py 7` or `python supplement.py 02`. Outputs are written to plates. Main figures use a width of 170 mm. PDF and SVG contain editable text. TIFF output is at 600 dpi. The reference exports use Arial. A font substitution may change spacing.

All results are aggregate estimates, individual simulation draws, bootstrap metrics or published feature summaries. No participant-level predictions are needed. The plots use the supplied analysis estimates without model refitting. For plots with confidence intervals, the CSV bounds or the recorded empirical bootstrap quantiles define interval limits. The smoothing of bootstrap profiles uses PtitPrince with Scott's rule and equal peak heights. The profiles stop at the sample range. The plotted intervals in S27b are credible intervals and the bands in S28 describe simulation scenarios.

## Where to find exact values

- Figure 2 uses three aggregate tables in data/agreement. tcga_candidates.csv records all 150 candidate runs. banks.csv describes the 30 five-run banks and fold_contrasts.csv records 60 paired fold comparisons.
- Figure 3 uses data/estimation/figure_values.csv for the original 45 rows across three screens and 15 methods. The columns delta_auroc, delta_ci_low and delta_ci_high are the difference and its two limits. paired_bootstrap.csv contains the 2,000 draws for Direct. Panel c adds six contrasts against the grouped initial panel and size-matched RF-RFE from initial_rfe.csv (delta_auc, lower and upper) for 45 comparisons across three screens.
- Figure 4. data/ga includes the six paired screen-by-repeat bootstrap series, schedule summaries, contrasts and recovery counts. The first value in each series is observed. Subsequent entries are resamples. The 32 by 20 budget exhausts the original candidate sets.
- Figures 5, 6 and S2. data/ampad/main includes centre-specific estimates, weights, bootstrap contrasts and the two original candidate sets paired to each adaptive fit. Each adaptive fit is counted once per centre and screen.
- Figure 7 uses data/corrected_summary.csv from the analysis with corrected tie handling. The added 20 banks per condition are separate from the original five-run bank shown in Figure 2. The run and unique rules count each eligible run and each distinct eligible panel, respectively. The mode rule chooses the most frequent eligible panel with score-based tie breaking. The best and start rules select the highest score and the fixed starting panel. For the latter, exact agreement and Jaccard across seeds equal one by design and are omitted. The run_minus column gives the AUROC of run voting minus that of the indicated rule. The low and high columns give paired percentile limits conditional on the fitted predictors and seed schedule.
- S10 uses adni_absolute, adni_paired and adni_paired_draws. S18 uses benchmark, benchmark_difference and benchmark_boot. S19 uses nested_fold and nested_overall.
- S20 uses the radiomics tables and the original cohort counts in the script. The colour of the count matrix encodes the logarithm of the positive count. Printed counts use their original scale. S21 uses nested_cv_auroc, heldout_intervals and primary_feature_importance. S23 uses the four null tables.
- S27 uses union_counts, shared_posterior, bayes_performance and blip. Missing intervals for the full Bayesian model are left missing. S28 uses sim_a, sim_b and sim_c. Regret values are multiplied by 1,000 to express them in units of 0.001.
- S33 uses the XGBoost results in data/screen_sensitivity. S34 uses the equal-weight screen averages in data/exchange_distance. The corresponding comprehensive analysis folders in Supplementary file 3 also provide the comparison of double and mixed proposals with single proposals.

The original benchmark, matched comparisons and exploratory extensions have distinct scopes. See Supplementary file 1 for the evaluation boundaries. The plotting code does not require access to the authors' machines.
