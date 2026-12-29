# WrapEvoFS enables auditable feature compression with regret-constrained representative locking

Junseo Park, Emma Schmidt, Shuxin Chi, Mostafa Fatehi Hassanabad, Leonard J. Foster and Huan Zhong

*for the Alzheimer’s Disease Neuroimaging Initiative*

[**Main article**](main.pdf) · [Supplementary information](supplementary.pdf) · [Figures](figures/) · [Editable manuscript](manuscript.docx) · [Editable tables](tables.docx) · [LaTeX](source/)

WrapEvoFS builds a compact starting panel from groups of correlated features. A vote then chooses an evaluated panel from the runs within 0.01 of the best mean development AUROC. [Method S1.26](supplementary.pdf#page=14) establishes when this choice minimises replacements within a set of candidates. [Figure 3](figures/Figure_3.pdf) measures how often the final panel changes when the search is repeated.

## Study materials

| File | Contents |
| --- | --- |
| [Article](main.pdf) | 27 pages, seven figures and three tables. The [Word manuscript](manuscript.docx) marks where to place the [figures](figures/) and [tables](tables.docx). |
| [Supplementary file 1](supplementary.pdf) | 90 pages, Methods S1.1–S1.29, Figures S1–S36 and Tables S1–S50 |
| [Supplementary file 2](supplementary/results.xlsx) | Aggregate results, expression comparisons and the decision guide |
| [Supplementary file 3](supplementary/software.zip) | Research code, aggregate inputs and tests. [Browse the same files](reproducibility/) |
| [Figure sources](source/figure_sources.zip) | Plotting code, aggregate data, [main intervals](reproducibility/figure_source/Intervals.csv) and [supplementary intervals](reproducibility/figure_source/Supplementary_intervals.csv) |

## Find the evidence

Page numbers below follow the printed supplement. Add one if the PDF viewer counts the cover. The [earlier protocol](history.md) occupies Methods S1.1–S1.18 and Tables S1–S33. For the adaptive analyses, begin with Methods S1.19–S1.29 on pp. 8–16.

| Question | Article or supplement | Data and code |
| --- | --- | --- |
| How does grouping affect the initial panel? | Figure 1, Table 1 and S40, p. 80 | [Grouping comparisons](reproducibility/stability/group_contrasts.csv) |
| Which runs qualified for voting? | Figure 2 and S5–S6, pp. 21–23 | [150 candidates](reproducibility/figure_source/data/agreement/tcga_candidates.csv) and [voting audit](reproducibility/vote_audit.csv) |
| What does voting minimise within one candidate set? | Method S1.26, p. 13 | [Check the ordering in TRANSBIG](reproducibility/cohort/geometry.py) |
| What changed across seeds and folds? | Figure 3 and Tables S37, S41–S44, pp. 79–82 | [TCGA](reproducibility/tcga_exchange/) and [TRANSBIG](reproducibility/cohort/) |
| How much does search effort matter? | Figure 5 and Figures S33–S34, pp. 51–52 | [Budget comparisons](reproducibility/search_budget/) |
| How did the results vary by centre? | Figures 6–7 and S9, S13–S14 | [AMP-AD estimates](reproducibility/figure_source/data/ampad/main/) |
| How often did resolving frequency ties change the result? | Figure S36 and Table S45, pp. 54 and 83 | [Reconstruct decisions](reproducibility/check_decisions.py) and [decompose pairs](reproducibility/pair_decomposition.py) |
| When does the choice of validation target change the decision? | Method S1.25 and Table S46, pp. 12 and 84 | [Worked example](reproducibility/priority/README.md) and [decision code](reproducibility/priority/target.py) |
| What if ties favour the starting panel? | Table S49, p. 87 | [Replacement counts](reproducibility/priority/results/summary.csv) and [paired differences](reproducibility/priority/results/contrasts.csv) |
| Do probe and gene comparisons agree? | Table 2 and Tables S47 and S50, pp. 85 and 88 | [Expression studies](reproducibility/expression/) and [annotation comparison](reproducibility/priority/units.py) |
| What happens under random labels? | Results, “Signal recovery and a negative control” | [Negative controls](reproducibility/null/) |

## Reading Figure 3

Each training condition yielded 20 final panels from 20 seed sets. Comparing every pair gives 190 pairs per condition. Each panel contributes to 19 pairs, so the pairs share observations.

The table shows **mean feature replacements per pair** under single exchanges. Lower values indicate greater agreement. The frequency rule chooses the most frequent qualifying panel and breaks ties by development AUROC.

| Design | Pairs | Most frequent panel | Run voting | Start priority¹ |
| --- | ---: | ---: | ---: | ---: |
| TRANSBIG cross-validation | 1,900 | 0.907 | 0.824 | 0.784 |
| TCGA glioma | 5,700 | 0.830 | 0.793 | 0.791 |
| TRANSBIG hospital holdouts² | 950 | 0.518 | 0.506 | 0.477 |

In the prespecified TRANSBIG comparison, voting reduced the total from 1,723 to 1,565 replacements across the same 1,900 pairs (**9.2%**). In the post hoc glioma comparison, the total fell from 4,732 to 4,520 (**4.5%**). The [underlying counts and unrounded means](reproducibility/priority/results/summary.csv) include the corresponding out-of-fold AUROCs.

¹ This post hoc rule favours the initial panel when it ties for the highest eligible frequency.

² Figure S35 and Table S49 report the hospital comparison. TRANSBIG used eight probes for prediction and full expression profiles for ranking.

**Changing the training sample can change the result.** In glioma, XGBoost ranked first among three screening methods for agreement across seed sets (mean Jaccard similarity 0.889) and last across training folds (0.150). [Figure 3c](figures/Figure_3.pdf) shows both comparisons.

## Reproduce the checks

Start from the repository root with a fresh Python 3.12 environment. These checks use the supplied aggregate records and synthetic examples. Once dependencies are installed, the checks run offline.

```bash
cd manuscript/reproducibility
python -m pip install -r requirements.txt
python -B review.py check
python -B check_ready.py
python -B priority/check.py
python -B replay_folds.py
python -B review.py test
```

The [Table S46 example](supplementary.pdf#page=85) illustrates why the validation target matters. With a minimum AUROC of 0.879 and a hold interval of 0.878–0.880, the checks should reproduce both decisions below.

| TRANSBIG validation target | Out-of-fold AUROC | Decision |
| --- | ---: | --- |
| Mean across all 20 seed sets | 0.880215 | Refit for independent validation |
| First seed set alone | 0.875466 | Redesign |

This comparison is retrospective. For a new study, specify the target and thresholds before examining the results.

The [computational guide](reproducibility/README.md) separates aggregate replay, public TRANSBIG refitting and controlled TCGA refitting. Use a separate environment for [figure generation](reproducibility/figure_source/README.md).

## Source and access

- Extract [the main source](source/manuscript.zip) and [the supplement source](source/supplementary.zip) into separate directories. Run pdfLaTeX three times on `main.tex` and `supplementary_information.tex`, respectively. Both include their artwork and compiled references.
- Check file integrity against [SHA256SUMS](SHA256SUMS) from this directory. The [research manifest](reproducibility/SHA256.json) covers the contents of the computational supplement.
- The public files exclude participant-level measurements, predictions, identifiers and fitted patient models. Access requirements are listed in the article and Method S1.18. Recreating the controlled analyses requires the original authorised inputs, partitions and column order.
- The [software licence](../LICENSE) covers the software. The authors have not assigned a separate open licence to the manuscript, figures, tables or aggregate study materials. Source datasets retain their providers’ terms.
