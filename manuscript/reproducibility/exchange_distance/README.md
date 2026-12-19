# Simultaneous feature exchanges

This is an experimental add-on for the existing WrapEvoFS 0.4.0 research checkout. The default selection policy is unchanged. The add-on imports private functions from the tested source tree. Later package versions may require adaptation.

## Use on a training partition

Place multiswap.py and two_swap.py together on the Python path, along with the same WrapEvoFS research source used in the experiment. Run `python -B two_swap.py` with assertions enabled to exercise the operator checks. Use a numeric training DataFrame with unique string column names and an aligned classification Series. Perform screening on the training rows only and keep the screen's column order. The function does not use RFECV.

```python
from multiswap import run_multiswap

double = run_multiswap(X_train, y_train, mode="double",
                       population_size=4, generations=3)
mixed = run_multiswap(X_train, y_train, mode="mixed",
                      population_size=4, generations=3)
control = run_multiswap(X_train, y_train, mode="double",
                        population_size=4, generations=3, uniform=True)
panel = double["selected_features"]
```

The caller supplies X_train and y_train. The wrapper is deliberately scoped to training partitions assigned to the exchange branch. It reports an error for another branch, fewer than two eligible removals or additions, odd population sizes or an infeasible unique-proposal quota. Keep partitions and seed choices fixed across arms. No external connections are used by the add-on.

## Operator

A proposal is a set of positions to remove from the starting panel and a set of replacements from outside it. Each proposal is relative to the same grouped starting panel. Positions are zero-based indices into the ordered list of representatives. The protected four variables and total panel size are fixed. Denote the initial size by k and the number of representatives by m. Single exchanges have (k − 4)(m − k) possible moves. Double exchanges have C(k − 4, 2) C(m − k, 2).

The double arm proposes simultaneous exchanges of two variables. The mixed arm alternates single and double exchanges within each generation in a 1:1 ratio. Seed panels are eligible even when all new proposals must change two variables. Returning the original panel is therefore a legitimate outcome. Population size and generation count control the number of proposals. A run never visits the same panel twice.

The first generation uses uniform draws without replacement. Subsequent GA proposals inherit removals and additions from separately selected tournament winners. If a mixed parent encodes a different count, its inherited set is reduced or extended to the prescribed count at random. Mutation independently replaces each eligible position with probability 0.25. After 12 failed attempts to generate an unseen child the operator uses an unseen uniform draw at the same exchange distance. NSGA-II ranks and crowding govern survival. The uniform control continues to draw without replacement at precisely the same per-generation exchange distances. The controls share the GA's first generation and evaluation count per run. Independent runs may overlap.

The four objectives are development AUROC, panel size, agreement with training subsamples and redundancy. Size is constant in these comparisons. Each run applies the existing Pareto choice rule including the seed. Five run winners are rescored with common 64-tree three-fold CV. The standard Jaccard medoid within 0.01 of the best rescored value determines the final panel.

## Study files

- protocol.json records the comparison chosen before the new evaluation. The study is retrospective.
- summary.csv gives mean out-of-fold macro OvR AUROC, interval endpoints, mean exact across-fold Jaccard and final change counts. A method named 4x3_ga or 8x5_ga is the archived single-exchange GA. The uniform suffix denotes the matched random control.
- paired.csv gives method-minus-reference differences. The vs_single contrast compares GA to GA or uniform to uniform.
- repeats.csv gives results separately for both five-fold repeats.
- folds.csv contains counts and search-space diagnostics without feature identities or participant records. A blank fallback count means the statistic is unavailable or inapplicable.
- verification.json records the number of rechecked scores, folds, fitted panels and distinct new candidate evaluations. The historical single-exchange arm was reused and verified in the same cohort.
- Figure S34 uses figure_source/supplement.py. The legend appears in Supplementary file 1.

The implementation was tested with Python 3.12, NumPy 2.5.1, pandas 3.0.3, SciPy 1.18.1 and scikit-learn 1.9.0. The original versioned inputs, training-only caches and cohort-specific execution scripts reside in the private study workspace. This review bundle contains no participant-level predictions or raw matrices.
