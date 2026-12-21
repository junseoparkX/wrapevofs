# WrapEvoFS

[![PyPI version](https://img.shields.io/pypi/v/wrapevofs.svg)](https://pypi.org/project/wrapevofs/)
[![Python versions](https://img.shields.io/pypi/pyversions/wrapevofs.svg)](https://pypi.org/project/wrapevofs/)
[![CI](https://github.com/junseoparkX/wrapevofs/actions/workflows/ci.yml/badge.svg)](https://github.com/junseoparkX/wrapevofs/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/wrapevofs.svg)](LICENSE)

WrapEvoFS selects a compact feature panel for binary or multiclass classification. It records the candidate panels, their development scores and the rule that determined the final choice.

[Main paper](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/main.pdf) · [Supplementary information](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/supplementary.pdf) · [Guide to the evidence](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript#find-the-evidence) · [Reproduce the results](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript/reproducibility)

## Study

**[WrapEvoFS enables auditable feature compression with regret-constrained representative locking](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript)**

How much does a molecular panel change when you repeat a search? Figure 3 compares changing the random seeds with changing the training samples. In the glioma study, XGBoost ranked first for panel agreement across seeds and last across training folds. In TRANSBIG cross-validation, resolving frequency ties by overlap accounted for 142 of the 158 fewer probe replacements with run voting compared with selection by frequency (Supplementary Table S45, p. 83).

| Goal | Start here |
|---|---|
| Read the results | [Illustrated manuscript](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/main.pdf) and [aggregate tables](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/supplementary/results.xlsx) |
| Check the reported numbers | [Study code and instructions](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript/reproducibility) or [download the code and aggregate data](https://raw.githubusercontent.com/junseoparkX/wrapevofs/main/manuscript/supplementary/software.zip) |
| Analyse a new dataset | [Adaptive search](#adaptive-search) or [reference pipeline](#reference-pipeline) |
| Inspect a saved decision | [Audit records](docs/ARTIFACT_SCHEMA.md) and [replay instructions](REPRODUCIBILITY.md) |

## Installation

Use Python 3.10, 3.11 or 3.12. Install the study's current [PyPI release](https://pypi.org/project/wrapevofs/0.4.1/) with

```bash
python -m pip install wrapevofs==0.4.1
```

The examples that use local files assume a checkout of this repository. For the paper's frozen research environment, follow the [study guide](https://github.com/junseoparkX/wrapevofs/blob/main/manuscript/reproducibility/README.md).

## Choose a workflow

| Workflow | How it sets panel size | Entry point |
|---|---|---|
| Adaptive search | Groups correlated features and compares ranked starting panels | `run_adaptive_search` |
| Reference pipeline | Uses recursive feature elimination with cross-validation to guide the search | `WrapEvoPipeline.run_full` or `wrapevofs run` |

[![Figure 1. Adaptive selection and representative locking with evaluation samples held out](https://raw.githubusercontent.com/junseoparkX/wrapevofs/main/.github/assets/figure-1-workflow.png)](https://github.com/junseoparkX/wrapevofs/blob/main/.github/assets/figure-1-workflow.pdf)

**Adaptive workflow.** Compare the initial panel with the result of repeated searches on development data. Freeze preprocessing, panel and model before evaluating held-out samples.

### Adaptive search

Start with a numeric pandas DataFrame and an aligned classification Series.
Fit imputation and screening on each training split before calling the selector.

```python
from wrapevofs import run_adaptive_search

fit = run_adaptive_search(X_train, y_train)
print(fit.mode, fit.selected_features)
print(fit.to_dict()["choices"]["predictive"])
```

The search considers AUROC, panel size, training agreement and redundancy.
It may keep the starting panel. A final scoring pass selects a representative
from the eligible runs. The tolerance applies to development scores only.
Evaluate the selected features on separate data.

Run [the synthetic example](https://github.com/junseoparkX/wrapevofs/blob/main/examples/toy_adaptive.py)
or read the [adaptive search guide](https://github.com/junseoparkX/wrapevofs/blob/main/docs/ADAPTIVE_V2_2.md).
The [Pareto search](https://github.com/junseoparkX/wrapevofs/blob/main/docs/PARETO_V2_2.md)
and [consensus search](https://github.com/junseoparkX/wrapevofs/blob/main/docs/CONSENSUS_V2_2.md)
also have separate entry points.

### Reference pipeline

```python
import pandas as pd

from wrapevofs import PipelineConfig, WrapEvoPipeline
from wrapevofs.artifacts import save_pipeline_result

data = pd.read_csv("examples/sample_radiomics.csv")
config = PipelineConfig.from_yaml("configs/synthetic_regret_smoke.yaml")
result = WrapEvoPipeline(config).run_full(
    data,
    target_column="MGMT_binary",
    drop_columns=["patient_id"],
    methods=["svm_l1"],
)
save_pipeline_result(result, "runs/api_smoke")
```

The bundled CSV is synthetic and contains no participant data.

## Command line

```bash
wrapevofs run \
  --csv examples/sample_radiomics.csv \
  --target MGMT_binary \
  --drop-columns patient_id \
  --out runs/cli_smoke \
  --config configs/synthetic_regret_smoke.yaml \
  --run-ga
```

Run `wrapevofs run --help` for the complete interface.
Use `wrapevofs --version` to report the installed package version. A run with a
matching atomic GA state can be continued by repeating its original command
with `--resume`. The command rejects mismatched or corrupt states.

## How representative locking works

1. Compute the gap between each candidate's development score and the best score.
2. Keep candidates within the selected tolerance. Repeated panels retain one vote per eligible run.
3. Select the eligible panel with the highest mean Jaccard similarity to the others. A sole eligible panel wins directly.
4. Compare tied similarities as exact fractions. Resolve exact ties by score, then panel size and a deterministic mask ordering.

The tolerance applies to development scores. Use an independent evaluation set to assess predictive performance. See [recommended settings](configs/recommended_regret_constrained.yaml) and [optional tolerance calibration](docs/TOLERANCE_CALIBRATION.md).

## Development and testing

```bash
git clone https://github.com/junseoparkX/wrapevofs.git
cd wrapevofs
python -m venv .venv
```

Activate the environment for your platform, then run

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests
python scripts/run_development_only_smoke.py
```

Install `.[all]` for optional selectors. The [checkpoint guide](docs/CHECKPOINT_RESUME.md) explains how to resume a search.

## Citation and licence

Use the [software citation](CITATION.cff) and cite the [study](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript) when reporting its results. Record the software release and commit used for the analysis. The [BSD 3-Clause licence](LICENSE) covers the software. The [study guide](https://github.com/junseoparkX/wrapevofs/tree/main/manuscript#source-and-access) describes access to the research materials.
