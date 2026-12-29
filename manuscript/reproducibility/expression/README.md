# Expression benchmarks

## Check the archived results offline

Run the commands in this directory with the dependencies in the parent folder. The following check reads aggregate tables only.

    python -B conditional.py check

In Supplementary file 2, the **Independent** sheet reports adaptive AUROC minus comparator AUROC for Hatzis. Two different random controls appear in adjacent rows. Row 55 repeats the primary draw from the three-draw analysis in rows 83–85.

| Row | Comparator | AUROC difference | Paired 95% interval | Identical refits |
| --- | --- | ---: | ---: | ---: |
| 54 | Random subset, size matched | −0.00736 | [−0.04032, +0.02582] | 0/5 |
| 55, 83 | Conditional draw 0 | −0.01088 | [−0.02890, +0.00473] | 2/5 |
| 84 | Conditional draw 1 | −0.01703 | [−0.04087, +0.00297] | 1/5 |
| 85 | Conditional draw 2 | −0.01088 | [−0.02890, +0.00473] | 3/5 |

For row 54, `train_adaptive.py` draws five subsets uniformly from the 60 screened probes at the adaptive panel size. The representative rule chooses one of the five using development scores and overlap. See `hatzis,adaptive,random` in [reference/paired.csv](reference/paired.csv).

For the conditional draws, [matched.py](matched.py) uses the grouped representatives, initial panels, search branch and first generation of each adaptive run. It assigns each remaining distinct candidate a uniformly drawn legal replacement of the same size, without replacement, in order of first visit. A repeated visit reuses the same replacement across all five runs. Each draw uses NumPy `SeedSequence([20261211, 42, draw])`. The runs use the same scoring, within-run selection and representative rule as the adaptive search. The comparison conditions on the observed search path. The draws share training partitions and test participants.

The [conditional reference tables](reference/conditional/) include 54 partition budgets, 108 panel comparisons against the initial and adaptive panels, nine summaries and 18 paired contrasts. The check reconciles the budgets, overlaps, panel sizes, exact matches, AUROC differences and probe counts across files. It checks refit counts against mean sizes and the Nogueira index. The grouped and adaptive Hatzis refit memberships are supplied below. Other refit memberships, bootstrap predictions and the full platform annotation require a rerun. The offline check reads the reported interval limits.

## Trace the Hatzis probes

[Hatzis_probes.csv](reference/conditional/Hatzis_probes.csv) covers the union of the grouped initial and adaptive panels across the full training fit and all five refits, separately with and without direct ESR1 probes. The two full-fit flags are binary. The final two columns count the five refits only. Each probe ID is a separate feature, even when two probes have the same symbol. The blank symbol for `215304_at` reflects the archived GPL96 annotation.

With ESR1 included, the full initial and adaptive panels shared six of seven probes. The adaptive panel replaced `209602_s_at` (GATA3) with `217838_s_at` (EVL). In all five refits, both procedures retained that GATA3 probe and neither selected that EVL probe. The symbols alone cannot establish probe specificity or biological interchangeability.

[Hatzis_controls.csv](reference/conditional/Hatzis_controls.csv) compares the full adaptive panel with each conditional draw. The first draw contained `215729_s_at` (VGLL1) in place of the EVL probe. Draws 0 and 2 yielded the same full panel but different numbers of identical refits. The last column compares the adaptive and control panels within each refit. The separate refit Jaccard statistic averages the ten pairs of refits **within** each procedure.

## Regenerate from the source archives

Use the published partitions supplied by the original repositories. Obtain these four source archives under their own terms and place the compressed files unchanged in a new raw/ folder here. The loaders check the compressed SHA-256 values recorded in stjude.py and hatzis.py. A new provider revision will fail that check. The software does not download or transmit data.

- [Stjude_Leukemia.zip](https://leo.ugr.es/elvira/DBCRepository/Leukemia/Stjude_Leukemia.zip) from [ELVIRA](https://leo.ugr.es/elvira/DBCRepository/Leukemia/Stjude.html).
- [GSE25055_series_matrix.txt.gz](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE25nnn/GSE25055/matrix/GSE25055_series_matrix.txt.gz) and [GSE25065_series_matrix.txt.gz](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE25nnn/GSE25065/matrix/GSE25065_series_matrix.txt.gz).
- [GPL96.annot.gz](https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL96/annot/GPL96.annot.gz) for the ESR1 sensitivity analysis.

Use two fresh output directories. Do not redistribute the inputs or newly produced training records. Freeze all training choices before scoring.

    python -B train_adaptive.py --workers 3 --out run
    python -B conditional.py train --source run --out conditional --workers 3
    python -B score_locked.py --out run
    python -B compare.py --out run
    python -B conditional.py score --source run --out conditional

The first stage checks compressed input hashes and parses training profiles only. Each task has one full fit (part 0) and five stratified four-fifths refits (parts 1–5). Both Hatzis analyses use the same participants. The sensitivity analysis excludes nine direct ESR1 probes before computing within-sample ranks. Both analyses require the whole expression profile for the rank transformation. Each partition has its own constant filter and ANOVA screen. The six methods include the post hoc size-matched RF-RFE comparison.

The second stage reads the sealed training output, verifies the training screens and locks, and freezes three conditional draws per partition. Each draw spans 18 partitions. Four partitions retain the starting panel. The other 14 use 60 proposals each. Counting each distinct candidate once per partition, including the starting candidates, gives 746 evaluations per draw. Shared scores can be reused. The nominal fit counts in [budgets.csv](reference/conditional/budgets.csv) measure the search budget, irrespective of elapsed time.

Both scoring commands verify the seals before reading test profiles. Binary AUROC uses positive-class scores. St. Jude uses macro one-versus-rest AUROC. Each interval uses 2,000 paired, class-stratified bootstrap samples with models fixed. An interval of [0, 0] for identical predictions gives no estimate of variability under retraining.

`compare.py` checks the six original methods and contrasts. The last command scores the three draws, reads the checksum-verified GPL96 annotation, rebuilds both Hatzis tables and compares all six output tables with the archived values. To repeat the comparison alone, run `python -B conditional.py compare --out conditional`. The absolute numerical tolerance is 10⁻¹². Investigate discrepancies in close decisions if software or platform versions differ.

## Tracking the two CA12 probes

After train_adaptive.py has written the six training records per task, run python -B probe_trace.py run from this directory. It reads the selected probe IDs, checks the full-fit overlap with the size-only control and counts refits that retain at least one of 204508_s_at and 215867_x_at. These two probe sets map to CA12 in the checksum-verified GPL96 annotation. In the primary Hatzis analysis they occur in three and two adaptive refits, respectively. Every refit contains one of them. See reference/probe_trace.json for the recorded counts in both analyses. Counts for individual probes alone do not establish joint recurrence.

## Scope of the expression replay

The training and scoring pipeline regenerates six rows per task in reference/summary.csv. Their method keys are rfecv_only, seeds_only, grouped_seed, adaptive, random and rfe_matched. The last uses the adaptive size within each fit. Two additional rows, rfe_8 and rf_importance_matched, and contrasts involving these methods are archived aggregate estimates only. Use the grouped_seed and adaptive rows and their paired contrast for the direct comparison in Tables 2 and S47. The conditional draws are a separate experiment.

Run python -B refit_pairs.py here to check the 40 probe comparisons in Table S47C without model fitting. In reference/refit_probes.json, each analysis gives the full fit and five refits in order. Only grouped and adaptive probe lists are present. The code compares the lists with the reported frequencies, then displays the ten intersection sizes in lexicographic pair order (1,2) through (4,5). The two adaptive analyses have different intersections for particular pairs and the same distribution of intersection sizes.
