# WrapEvoFS enables auditable feature compression with regret-constrained representative locking

[Main manuscript](main.pdf) · [Supplementary information](supplementary.pdf) · [Editable manuscript](manuscript.docx) · [Tables](tables.docx) · [Figures](figures/) · [Aggregate results](supplementary/results.xlsx) · [Reproduction instructions](reproducibility/README.md)

The study asks which molecular panel a laboratory should carry forward when repeated searches yield similar scores but different features. We analyse changes in training samples and search seeds separately.

- **Glioma.** The screen with the most consistent panels across seeds ranked last across training folds.
- **TRANSBIG breast tumours.** Resolving frequency ties by overlap accounted for 142 of the 158 fewer probe replacements observed with voting relative to frequency selection.
- **Validation planning.** The worked example compares a performance target averaged over seed sets with one specified in advance for a single set.

## Find the evidence

The [supplement](supplementary.pdf) has 90 pages including the cover. The guide uses printed page numbers. Add one if your viewer counts the cover as page 1.

For the current analyses, start with Methods S1.19–S1.29 (pp. 8–16), Figures S30–S36 (pp. 48–54) and Tables S34–S50 (pp. 77–88).

| Question | Where to look | Data or code |
|---|---|---|
| How does grouping affect the starting panel? | Figure 1, Table 1 and Table S40 (p. 80) | [Grouping comparisons](reproducibility/stability/group_contrasts.csv) |
| How do the candidate panels compare in TCGA? | Figure 2 and Figures S5–S6 (pp. 21–23) | [Run scores and distances](reproducibility/figure_source/data/agreement/tcga_candidates.csv) |
| When do repeated panels change the vote? | Figure 2 and Tables S38–S39 (pp. 79–80) | [Decisions for each bank](reproducibility/vote_audit.csv) |
| What does the single-exchange result prove? | Method S1.26 (p. 13) | [Check the ordering in TRANSBIG](reproducibility/cohort/geometry.py) |
| How does agreement change across seeds and training folds? | Figure 3 and Tables S37, S43 and S49 (pp. 79, 82 and 87) | [TCGA](reproducibility/tcga_exchange/) and [TRANSBIG](reproducibility/cohort/) |
| How much of the difference comes from frequency ties? | Figure S36 and Table S45 (pp. 54 and 83) | [Reconstruct Table S45](reproducibility/check_decisions.py) and [decompose pairs](reproducibility/pair_decomposition.py) |
| What changes when ties favour the initial panel? | Table S49 (p. 87) | [Replacements and AUROC](reproducibility/priority/results/summary.csv) and [paired differences](reproducibility/priority/results/contrasts.csv) |
| How does the search budget affect the results? | Figure 5 and Tables S41–S42 (p. 81) | [Search budgets](reproducibility/search_budget/) |
| Which procedure should go forward for validation? | Method S1.25 (p. 12) and Table S46 (p. 84) | [Decision example](reproducibility/priority/target.py) and [instructions](reproducibility/priority/README.md) |
| What inputs do the expression studies require? | Table 2 and Table S50 (p. 88) | [Expression study](reproducibility/expression/) and [probe and gene comparisons](reproducibility/priority/units.py) |
| How does the method perform on random labels? | Results, Signal recovery and a negative control | [Null controls](reproducibility/null/) |

## Reproduce the checks

The [computational supplement](reproducibility/) includes the study implementation and the inputs for replay. These checks require no participant data. Start at the repository root in a fresh Python 3.12 environment.

~~~bash
cd manuscript/reproducibility
python -m pip install -r requirements.txt
python -B review.py check
python -B check_ready.py
python -B priority/check.py
python -B replay_folds.py
python -B review.py test
~~~

See the [guide](reproducibility/README.md) for a separate public TRANSBIG refit environment, access to controlled analyses and an example of supplying new development summaries. The full TCGA refit requires authorised access to the original inputs. The [downloadable ZIP](supplementary/software.zip) contains the same files under WrapEvoFS_review.

## Interpreting the checks

- The single-exchange proof concerns eligible candidates in one set of five runs. Figure 3 measures differences between final panels across seed sets.
- The TRANSBIG comparison uses eight probes for classification. Computing within-sample ranks requires the full expression profile. Favouring the starting panel in frequency ties was a post hoc comparison.
- The code in [choose_new.py](reproducibility/cohort/choose_new.py) accepts new development summaries. The example threshold is illustrative. Independent validation requires a separate evaluation sample.

## Source and access

- [Main LaTeX source](source/manuscript.zip) and [supplementary LaTeX source](source/supplementary.zip) include the required figures. Build instructions are inside each archive.
- [Figure source and aggregate plotting inputs](source/figure_sources.zip) accompany the seven main figures. The supplementary LaTeX archive contains all supplementary figures.
- [Earlier study materials](history.md) document the protocol used for historical comparisons.

The archive contains aggregate records and synthetic examples. It excludes individual measurements, predictions, participant identifiers and fitted patient models. Recreating the original cohort analyses requires the data, feature order, partitions and permissions described in Data availability. The package licence applies to software under its terms. The authors have not applied a separate open licence to manuscript text, figures, tables or aggregate research materials. Source data remain subject to provider terms.
