"""Training-only consensus from repeated random forest elimination paths."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.multiclass import type_of_target

from wrapevofs.selectors.stability import _integer, _RF_PARAMS


@dataclass(frozen=True)
class ConsensusProfile:
    """One selected subset per resample, with counts in input column order."""

    feature_names: tuple[str, ...]
    refit_subsets: tuple[tuple[str, ...], ...]
    ranked_features: tuple[str, ...]
    counts: np.ndarray

    @property
    def target_size(self) -> int:
        return len(self.refit_subsets[0])

    @property
    def repeats(self) -> int:
        return len(self.refit_subsets)

    def jaccard(self, features: Sequence[str]) -> float:
        """Mean intersection over union with each refit, rounded once."""
        if isinstance(features, str) or not all(isinstance(name, str) for name in features):
            raise ValueError("features must be a sequence of feature names.")
        selected = set(features)
        if len(selected) != len(features) or not selected.issubset(self.feature_names):
            raise ValueError("features must be unique and present in X.")
        histogram = Counter(len(selected.intersection(s)) for s in self.refit_subsets)
        total = len(selected) + self.target_size
        overlap = sum(Fraction(n * common, total - common) for common, n in histogram.items())
        return float(overlap / self.repeats)


def refit_consensus(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    target_size: int = 8,
    repeats: int = 20,
    sample_fraction: float = 0.80,
    n_estimators: int = 48,
    random_state: int = 42,
    n_jobs: int = 1,
) -> ConsensusProfile:
    """Halve the feature pool on each stratified training subsample.

    Each class contributes max(1, floor(sample_fraction * class size)) rows
    without replacement. Each elimination path uses the same rows throughout.
    Final inclusion counts rank the features, then summed importance from the
    target-size forests, then feature name.
    """
    target_size = _integer(target_size, "target_size", 1)
    repeats = _integer(repeats, "repeats", 2)
    n_estimators = _integer(n_estimators, "n_estimators", 1)
    random_state = _integer(random_state, "random_state", 0)
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, Integral) or n_jobs == 0:
        raise ValueError("n_jobs must be a nonzero integer.")
    if not isinstance(sample_fraction, Real) or not 0 < sample_fraction < 1:
        raise ValueError("sample_fraction must be strictly between 0 and 1.")
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series) or X.empty:
        raise ValueError("Provide a nonempty feature DataFrame and target Series.")
    if not X.index.equals(y.index):
        raise ValueError("X and y must have the same ordered row index.")
    names = tuple(X.columns)
    if not all(isinstance(s, str) and s for s in names) or len(set(names)) != len(names):
        raise ValueError("X must have unique nonempty string feature names.")
    if target_size > len(names):
        raise ValueError("target_size cannot exceed the feature count.")
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("X must contain finite numeric values.")
    if y.isna().any() or type_of_target(y) not in ("binary", "multiclass"):
        raise ValueError("Require classification labels without missing values.")
    labels, classes = pd.factorize(y)
    if len(classes) < 2 or np.bincount(labels).min() < 2:
        raise ValueError("Require at least two classes with at least two samples each.")

    rng = np.random.default_rng(random_state)
    groups = [np.flatnonzero(labels == i) for i in range(len(classes))]
    sizes = [max(1, int(len(group) * sample_fraction)) for group in groups]
    subsets = []
    counts = np.zeros(len(names), dtype=int)
    importance = np.zeros(len(names))
    for _ in range(repeats):
        rows = np.concatenate([
            rng.choice(group, size=size, replace=False) for group, size in zip(groups, sizes)
        ])
        rng.shuffle(rows)
        active = np.arange(len(names))
        while True:
            model = RandomForestClassifier(
                **_RF_PARAMS, n_estimators=n_estimators, n_jobs=int(n_jobs),
                random_state=int(rng.integers(2**31)),
            )
            model.fit(values[np.ix_(rows, active)], labels[rows])
            scores = model.feature_importances_
            if len(active) == target_size:
                counts[active] += 1
                importance[active] += scores
                subsets.append(tuple(names[j] for j in active))
                break
            keep = max(target_size, (len(active) + 1) // 2)
            order = np.lexsort((rng.permutation(len(active)), -scores))
            active = np.sort(active[order[:keep]])

    ranked = sorted(range(len(names)), key=lambda j: (-counts[j], -importance[j], names[j]))
    counts.setflags(write=False)
    return ConsensusProfile(names, tuple(subsets), tuple(names[j] for j in ranked), counts)
