# Synthetic no-signal control

## Methods

We generated 24 independent binary classification problems. Each had 1,000 independent standard normal predictors and independent Bernoulli(0.5) labels. Separate random streams generated predictors and labels for 240 training and 600 test observations per problem. On each training set, we retained the 60 predictors with the largest univariate ANOVA F statistics. We then reran grouping, repeated subsampling, adaptive search and representative selection with the fixed v2.2 settings. Comparators were the grouped starting panel and the highest-ranked training ANOVA predictors, the latter matched to the adaptive panel size.

We froze and verified all 24 training decisions before generating any test observations. A 500-tree class-balanced random forest with maximum depth 12, minimum leaf size 2 and seed 51100 was fitted on each training panel. We evaluated the probability of class 1 by AUROC on the independent test sample. The unit of analysis was the generated problem. We report arithmetic means and nominal two-sided 95% Student t intervals with 23 degrees of freedom. Between-method intervals use paired within-problem differences. No hyperparameter or threshold was adjusted.

## Results

Across 24 independent problems, the adaptive procedure achieved a mean test AUROC of 0.4984 (95% CI 0.4871 to 0.5096). The grouped starting panel achieved 0.4955 (0.4851 to 0.5059), and size-matched ANOVA achieved 0.5024 (0.4916 to 0.5131). The paired difference for the adaptive procedure was +0.0028 (−0.0025 to +0.0082) against the starting panel and −0.0040 (−0.0142 to +0.0061) against ANOVA. All three test intervals included 0.5. The adaptive panel's mean development score at locking was 0.7248 (0.7102 to 0.7393).

The adaptive procedure selected 7.875 predictors on average and the grouped starting panel selected 7.708. The two sets were identical in nine of 24 problems. The search expanded its range in 20 problems and applied single-variable exchanges in four.

## Interpretation

Under the null, the expected test AUROC is 0.5. Development scores reuse the training data after supervised screening and selection. They do not provide independent performance estimates. This diagnostic can reveal conspicuous inflation on independent null draws. It cannot establish that every source of leakage is absent, validate preprocessing in an external cohort or establish equivalence to chance.

## Reproduction

From this folder use a new output directory called run. Run the trainer before the independent evaluation. The reference folder contains only the original study aggregate rows. The test checks the newly generated record.

    python -B train_null.py --out run --workers 3
    python -B evaluate_null.py --out run --workers 3
    python -B -m pytest -q -p no:cacheprovider test_synthetic_null.py
    python -B compare.py

The last command compares all new scores and summary intervals against the stored aggregate values. Use the scientific dependencies from the parent folder.
