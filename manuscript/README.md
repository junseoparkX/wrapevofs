# Choosing a molecular panel after repeated feature selection with WrapEvoFS

[Read the manuscript](manuscript.pdf) · [Editable manuscript](manuscript.docx) · [Tables](tables.docx) · [Figures](figures/) · [Supplementary information](supplementary/information.pdf) · [Aggregate results](supplementary/results.xlsx) · [Reproduction instructions](reproducibility/README.md)

This research manuscript examines two decisions in molecular feature selection. When should a laboratory stop searching, and which of five observed panels should it keep for validation? The study separates changes of search seed from changes of training samples. Results are retrospective and concern selection procedures. No panel is offered for clinical use.

## Find the evidence

| Question | In the paper | Reproducible material |
|---|---|---|
| What does stopping at the initial panel change? | Table 1 and Table S40 | [Grouped and ungrouped comparisons](reproducibility/stability/group_contrasts.csv) |
| When do repeated panels change the decision? | Figure 2 and Tables S38–S39 | [Original vote records](reproducibility/vote_audit.csv), [fold replay](reproducibility/replay_folds.py) |
| How often do repeated searches return the same panel? | Figure 7 and Table S37 | [Corrected estimates](reproducibility/stability/corrected_summary.csv), [run-level examples](reproducibility/stability/examples.csv) |
| What happens at a matched search budget? | Figure 4 | [Search budgets](reproducibility/search_budget/) |
| What inputs are needed in the expression studies? | Table 2 | [Expression protocol](reproducibility/expression/) |
| How does the method perform on random labels? | Results, Section 3.6 | [Null controls](reproducibility/null/) |

## Reproduce the checks

The [software at the root](../README.md) is the maintained package. The [computational supplement](reproducibility/) is a self-contained copy of the study code with fixed inputs for replay. The latter includes a separately labelled study snapshot, 0.3.0+exact1. It and the maintained package 0.4.1 compare Jaccard means exactly when choosing the constrained medoid. Older estimates are preserved for audit. Use the corrected summaries for Figure 7.

From the repository root, in a fresh Python 3.12 environment, run the following commands.

~~~bash
cd manuscript/reproducibility
python -m pip install -r requirements.txt
python -B review.py check
python -B replay_decisions.py
python -B audit_votes.py
python -B replay_folds.py
python -B stability/check.py
python -B panel_example.py --rule vote --out demo
~~~

The final command runs the worked synthetic example in Supplementary Method S1.25. See the [computational supplement guide](reproducibility/README.md) for full commands, expected outputs and data access requirements. The [downloadable ZIP](supplementary/software.zip) has the same files under WrapEvoFS_review. Work in that folder when using the ZIP.

## Source and access

- [Main LaTeX source](source/manuscript.zip) and [supplementary LaTeX source](source/supplementary.zip) include the required figures. Build instructions are inside each archive.
- [Figure source and aggregate plotting inputs](source/figure_sources.zip) accompany the seven main figures. The supplementary LaTeX archive contains all supplementary figures.
- [File checksums](SHA256SUMS) cover the manuscript and its supporting files. From this directory, use `sha256sum -c SHA256SUMS` on systems that provide it.
- [Earlier study materials](history.md) document the protocol used for historical comparisons.

The archive contains aggregate records and synthetic examples. It excludes individual measurements, predictions, participant identifiers and fitted patient models. Recreating the original cohort analyses requires the data, feature order, partitions and permissions described in Data availability. The package licence applies to software under its terms. The authors have not applied a separate open licence to manuscript text, figures, tables or aggregate research materials. Source data remain subject to provider terms.

