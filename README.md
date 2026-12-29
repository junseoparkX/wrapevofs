# WrapEvoFS

[![CI](https://github.com/junseoparkX/wrapevofs/actions/workflows/ci.yml/badge.svg)](https://github.com/junseoparkX/wrapevofs/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/wrapevofs.svg)](https://pypi.org/project/wrapevofs/)
[![Python](https://img.shields.io/pypi/pyversions/wrapevofs.svg)](https://pypi.org/project/wrapevofs/)
[![Software license](https://img.shields.io/badge/software-BSD--3--Clause-blue.svg)](https://github.com/junseoparkX/wrapevofs/blob/main/LICENSE)

**WrapEvoFS (Wrapper Evolutionary Feature Selection)** selects compact feature panels for binary and multiclass classification. It groups correlated features, builds a starting panel from group representatives and records how each candidate scored. When several runs score nearly as well as the best run, a vote selects one of the evaluated panels.

[**Quick start**](#quick-start) · [Manuscript](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/main.pdf) · [Supplement](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/supplementary.pdf) · [Data and code by figure](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript#find-the-evidence) · [Reproduce the results](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript#reproduce-the-checks)

## Key Results

**Panel size.** In 491 participants with glioma, WrapEvoFS selected **7.73 features** on average before evolutionary search and retained that mean panel size after search. Recursive feature elimination with cross-validation averaged **13.63 features** under different size limits.

**Repeatability.** We repeated the single-exchange search with 20 seed sets per training condition. Compared with choosing the most frequent qualifying panel, voting reduced mean feature replacements per pair of final panels by **9.2% in TRANSBIG** (prespecified) and **4.5% in glioma** (post hoc). Resolving frequency ties by panel overlap explained most of the reduction.

[![Figure 1. The workflow separates training and evaluation. A grouped starting panel can proceed directly to fitting or undergo search and voting.](https://raw.githubusercontent.com/junseoparkX/wrapevofs/main/.github/assets/figure-1-workflow.png)](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/figures/Figure_1.pdf)

*Figure 1. Fit screening and panel selection on the training data. Freeze preprocessing, the panel and the classifier together before evaluation.*

| Question | Where to look |
| --- | --- |
| Does further search improve on the starting panel? | [Table 1](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/main.pdf#page=13) and [matched comparisons](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/reproducibility/stability/group_contrasts.csv) |
| When does the vote minimise feature replacements? | [Voting rule](#how-voting-selects-a-panel) and [proof in Method S1.26](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/supplementary.pdf#page=14) |
| Does agreement across seeds carry over to new training folds? | [Figure 3](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/figures/Figure_3.pdf) and [results by screening method](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/reproducibility/figure_source/data/corrected_summary.csv) |
| Would I refit the panel for independent validation? | [Table S46](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/supplementary.pdf#page=85) and [worked example](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript/reproducibility/priority) |

## Quick start

Use Python 3.10–3.12. The paper uses [WrapEvoFS 0.4.1](https://pypi.org/project/wrapevofs/0.4.1/).

```bash
python -m pip install wrapevofs==0.4.1
```

### Adaptive search

This example uses 80 synthetic samples and 12 features. It prints the search mode and selected features, then checks that the panel appears in the search records.

```python
import numpy as np
import pandas as pd
from wrapevofs import AdaptiveConfig, run_adaptive_search

rng = np.random.default_rng(42)
X = pd.DataFrame(rng.normal(size=(80, 12)), columns=[f"x{i}" for i in range(12)])
y = (X["x0"] + X["x1"] + rng.normal(size=len(X)) > 0).astype(int)

config = AdaptiveConfig(
    refit_repeats=3, refit_trees=4, n_estimators=4, locking_trees=8, generations=2
)
fit = run_adaptive_search(X, y, config=config)
print(fit.mode, fit.selected_features)
assert fit.selected_features in [tuple(run["features"]) for run in fit.bank]
```

For your own data, use one row per sample and one column per feature. Supply a finite numeric DataFrame with unique feature names and a classification Series with the same index. Fit imputation and screening inside each training split. The example uses a small budget for speed. The [adaptive search guide](https://github.com/junseoparkX/wrapevofs/blob/main/docs/ADAPTIVE_V2_2.md) describes the research settings.

### How voting selects a panel

1. Score the candidate panels on shared development folds. In the study, each run within 0.01 of the best mean AUROC qualified.
2. Give each qualifying run one vote. Repeated panels count once per qualifying run.
3. Select the panel with the highest mean Jaccard similarity to the other qualifying runs. A sole qualifier wins directly.
4. Compare similarities as exact fractions. Break ties by higher score, smaller size and deterministic mask order.

**What the vote guarantees.** Suppose at most five runs qualify and each replaces at most one feature in the same starting panel of at least five features. Among the qualifying panels, the vote minimises the total number of replacements needed to match all qualifying runs. [Method S1.26](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/supplementary.pdf#page=14) gives the proof.

The 0.01 tolerance applies to the observed development AUROC. Measure predictive performance on held-out data and assess repeatability by [comparing panels across searches](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript#reading-figure-3).

### Reference pipeline

The earlier workflow uses recursive feature elimination with cross-validation to guide panel size. From a repository checkout, run it on the bundled synthetic CSV.

```bash
wrapevofs run --csv examples/sample_radiomics.csv --target MGMT_binary --drop-columns patient_id --out runs/cli_smoke --config configs/synthetic_regret_smoke.yaml --run-ga
```

Use [WrapEvoPipeline.run_full](https://github.com/junseoparkX/wrapevofs/blob/main/REPRODUCIBILITY.md) for the Python workflow. See the [artifact schema](https://github.com/junseoparkX/wrapevofs/blob/main/docs/ARTIFACT_SCHEMA.md) to inspect a saved decision and the [checkpoint guide](https://github.com/junseoparkX/wrapevofs/blob/main/docs/CHECKPOINT_RESUME.md) to resume a run.

## Development

```bash
git clone https://github.com/junseoparkX/wrapevofs.git
cd wrapevofs
python -m venv .venv
```

Activate the environment, then run

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests
python examples/toy_adaptive.py
```

Install `.[all]` for optional selectors. The [computational supplement](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript/reproducibility) uses separate environments for offline replay and public cohort refitting.

## Citation and access

Cite the [manuscript](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript) for the study and [the software](https://github.com/junseoparkX/wrapevofs/blob/main/CITATION.cff) for the implementation. Record the package version and Git commit used in your analysis.

The [BSD 3-Clause licence](https://github.com/junseoparkX/wrapevofs/blob/main/LICENSE) covers the software. See [source and access](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript#source-and-access) for the manuscript, figures, data permissions and controlled inputs.
