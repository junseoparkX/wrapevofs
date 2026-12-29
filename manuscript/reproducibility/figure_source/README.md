# Figure sources and numerical estimates

The plotting scripts read aggregate results from `data/`. You can inspect the numerical comparisons without installing any plotting software.

| Material | Contents |
| --- | --- |
| [Main intervals](Intervals.csv) | 107 estimates and paired contrasts for the main figures |
| [Supplementary intervals](Supplementary_intervals.csv) | 370 estimates with interval types and source filenames |
| [Screen comparisons](data/corrected_summary.csv) | Seed and fold agreement, exact matches and paired AUROC differences |
| [Single-exchange decisions](data/priority.csv) | Counts, replacement means, agreement and AUROC for each rule |

## Build the figures

Use a separate Python 3.12 environment. Run the following in a working copy of this directory to keep the archived inputs intact. The scripts write to `plates/`. Fonts and plotting-library versions affect spacing. The supplied fonts include Inter and Arimo. Some plots also use Arial.

```bash
python -m pip install -r requirements.txt
python workflow_labels.py
python agreement.py
python redraw.py
```

| Output | Command or input |
| --- | --- |
| Figure 1 | `workflow_labels.py` adds stage labels to the vector artwork in `workflow/`. It also writes the editable `Figure_1.svg`. |
| Figure 2 | `agreement.py` reads the original 30 candidate banks from `data/agreement/`. |
| Figures 3–7 | `redraw.py` calls `comparisons.py` for Figures 3, 5 and 7. Use `python redraw.py 3` for the repeated-search comparison alone. |
| S2, S10, S13, S18–S21, S23, S27, S33–S34 | `python render_si.py`. Use `python render_si.py 13` to verify the 27 S13 estimates and render that figure. |
| S12, S28, S35 | `python supplement.py 12 28 35` |
| S17 and S26 | `python detail.py` produces individual chart layers. |
| S36 | `python choice.py` reads the fixed-seed AUROCs, decision rules and replacement counts. |

The supplementary LaTeX archive contains the complete set of final vector figures, including composite artwork. The scripts above regenerate specific figures or chart layers. The interval columns distinguish confidence intervals, credible intervals and other summaries.

## Where to find exact values

- Figure 2 uses four aggregate tables in data/agreement. tcga_candidates.csv records all 150 candidate runs. banks.csv describes the 30 five-run banks and fold_contrasts.csv records 60 paired fold comparisons. The TCGA columns in eligible_panels.csv come directly from vote_audit.csv in Supplementary file 3. Cell labels count eligible runs. Five banks have one such run and six more have several copies of one panel. The other 19 banks have multiple distinct eligible panels. Run voting retains the highest scorer in 12 and changes the panel in seven.
- Figure 3a uses n0, n1 and n2 for the single exchange in data/tcga_exchange.csv. The 5,700 seed-bank pairs per rule share banks. These counts describe observed replacements and carry no independence assumption. Panels b–d use data/corrected_summary.csv. Panel c shows mean Jaccard similarity across seed banks (circles) and across training folds (squares) for each screen under run voting. Horizontal lines connect the estimates on the same quantitative axis. The 20 banks per condition are separate from the original five-run bank in Figure 2. Run voting counts eligible runs. The distinct-panel rule counts each distinct eligible panel once. The most frequent rule breaks frequency ties by score. Highest score and initial panel denote best and start. Seed agreement of the initial panel is fixed by design. The run_minus column gives the AUROC of run voting minus the AUROC of the indicated comparator. The low and high columns give paired conditional bootstrap percentile limits.
- Figure 3e,f use data/tcga_exchange.csv and data/gse7390_exchange.csv. The matched arms use one or two exchanges per proposal. The mean_replacements column gives the average number of features replaced between two panels. Each pair has the same size within its training condition. TCGA panels contain six to eight features. The GSE7390 searches use eight probes. Figure 3f shows repeated cross-validation for oestrogen receptor status. Figure S35 compares that design with leave-one-site-out evaluation using the same GSE7390 table. Fold and seed Jaccard values refer to different sources of variation. Use python redraw.py 3 and python supplement.py 35 to run these plots separately. Figure S35 uses repeatability.py.
- Figure 4 uses data/estimation/figure_values.csv for the original 45 rows across three screens and 15 methods. The columns delta_auroc, delta_ci_low and delta_ci_high are the difference and its two limits. paired_bootstrap.csv contains the 2,000 draws for Direct. Panel c uses 15 comparators per screen, including the grouped initial panel and size-matched RF-RFE from initial_rfe.csv (delta_auc, lower and upper).
- Figure 5. data/ga includes the six paired screen-by-repeat bootstrap series, schedule summaries, contrasts and recovery counts. The first value in each series is observed. Subsequent entries are resamples. Panel c shows paired estimates and percentile limits. Panel d counts matches to the exhaustive choice out of 30 for each budget and algorithm. The 32 by 20 budget exhausts the original candidate sets.
- Figures 6, 7 and S2. data/ampad/main includes centre-specific estimates, weights, bootstrap contrasts and the two original candidate sets paired to each adaptive fit. Each adaptive fit is counted once per centre and screen. Figure 7a uses one colour scale from 0 to 84. Figure 7b assigns the same letter to copies of the same panel within a bank. All 24 original banks had five distinct panels each. Figure 7c joins the two cap comparisons and Figure 7d shades gaps up to 0.01.
- S10 uses adni_absolute and adni_paired. The archived adni_paired_draws are retained to inspect the distributions. S12 uses adni_omics and adni_intersections. To draw both ADNI figures alone run python adni_panels.py. The intersection counts use upsetplot.query, then Matplotlib draws the bars and membership matrix. The design follows Lex et al., Visualization of Intersecting Sets, https://doi.org/10.1109/TVCG.2014.2346248. S18 uses benchmark, benchmark_difference and benchmark_boot. S19 uses nested_fold and nested_overall.
- S20 uses the radiomics tables and the original cohort counts in the script. The colour of the count matrix encodes the logarithm of the positive count. Printed counts use their original scale. S21 uses nested_cv_auroc, heldout_intervals and primary_feature_importance. S23 uses the four null tables.
- S27 uses union_counts, shared_posterior, bayes_performance and blip. Missing intervals for the full Bayesian model are left missing. S28 uses sim_a, sim_b and sim_c. Regret values are multiplied by 1,000 to express them in units of 0.001.
- S33 uses the XGBoost results in data/screen_sensitivity. S34 uses the equal-weight screen averages in data/exchange_distance. The corresponding comprehensive analysis folders in Supplementary file 3 also provide the comparison of double and mixed proposals with single proposals.

The original benchmark, matched comparisons and exploratory extensions have distinct scopes. See Supplementary file 1 for the evaluation boundaries. The plotting code does not require access to the authors' machines.

## Figure S36 and the workflow

Run python choice.py to plot the twenty fixed-seed means from data/single_seed_auroc.csv and the pair counts from data/initial_choice.csv. Panel a connects the repeat AUROCs with the same mean marked by a square and shades the hold band at 0.879. Panel b gives both decisions from data/ties.json. Panel c plots signed totals from paired comparisons. In Figure 1 step 7 freezes preprocessing, panel and fitted model on the training partition. Step 8 applies the frozen procedure to held-out samples.

Figure 3a, b and d include the start-priority control. The new rows use data/priority.csv, data/paired.csv and the priority_counts field of data/ties.json. The source files are priority/results/summary.csv, contrasts.csv and decisions.json in the computational supplement. Panels e and f add the post hoc start-priority comparison from data/priority.csv for single exchanges only. The other four rules have both operators. Figure 1 step 3 shows the four TCGA prefix sizes. Figure S36b distinguishes averaging over 20 sets from use of the first set alone.
