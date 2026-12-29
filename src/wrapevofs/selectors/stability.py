"""Estimate feature selection frequencies within a development partition."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.multiclass import type_of_target


_RF_PARAMS = {"class_weight": "balanced", "max_depth": 12, "min_samples_leaf": 2}


def _integer(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


@dataclass(frozen=True)
class StabilityProfile:
    """Top-k RF selection frequencies in input column order."""

    feature_names: tuple[str, ...]
    target_k: int
    counts: np.ndarray
    positive_votes: np.ndarray
    frequencies: np.ndarray
    core_mask: np.ndarray
    repeats: int
    sample_fraction: float
    core_fraction: float
    min_frequency: float
    n_estimators: int
    random_state: int
    n_jobs: int

    @property
    def core_features(self) -> tuple[str, ...]:
        return tuple(name for name, keep in zip(self.feature_names, self.core_mask) if keep)

    def to_dict(self) -> dict[str, Any]:
        """Report the training decisions without sampled row indices or labels."""
        return {
            "method": "stratified_subsample_rf_impurity_top_k",
            "target_k": self.target_k,
            "core_features": list(self.core_features),
            "selection_counts": dict(zip(self.feature_names, self.counts.tolist())),
            "positive_selection_counts": dict(zip(self.feature_names, self.positive_votes.tolist())),
            "frequencies": dict(zip(self.feature_names, self.frequencies.tolist())),
            "settings": {
                "repeats": self.repeats,
                "sample_fraction": self.sample_fraction,
                "core_fraction": self.core_fraction,
                "min_frequency": self.min_frequency,
                "n_estimators": self.n_estimators,
                "random_state": self.random_state,
                "n_jobs": self.n_jobs,
                **_RF_PARAMS,
            },
        }

    def _mask(self, mask: np.ndarray) -> np.ndarray:
        values = np.asarray(mask)
        if values.shape != self.core_mask.shape or (
            values.dtype != bool and not np.all((values == 0) | (values == 1))
        ):
            raise ValueError("mask must be a binary vector aligned to the feature columns.")
        return values.astype(bool, copy=False)

    def dice(self, mask: np.ndarray) -> float:
        """Mean Dice overlap with the equal-size top-k subsample selections."""
        mask = self._mask(mask)
        return float(2 * self.frequencies[mask].sum() / (self.target_k + mask.sum()))

    def repair(self, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Keep all core features and cap size, allowing smaller nonempty subsets."""
        child = self._mask(mask) | self.core_mask
        excess = int(child.sum()) - self.target_k
        if excess > 0:
            removable = np.flatnonzero(child & ~self.core_mask)
            child[rng.choice(removable, size=excess, replace=False)] = False
        elif not child.any():
            child[rng.integers(child.size)] = True
        return child

    def initial_population(
        self, population_size: int, rng: np.random.Generator
    ) -> list[np.ndarray]:
        """Fill free slots with frequency-weighted sampling without replacement."""
        population_size = _integer(population_size, "population_size", 2)
        free = np.flatnonzero(~self.core_mask)
        weights = 0.25 + self.frequencies[free]
        weights /= weights.sum()
        required = self.target_k - int(self.core_mask.sum())
        population = []
        for _ in range(population_size):
            mask = self.core_mask.copy()
            mask[rng.choice(free, size=required, replace=False, p=weights)] = True
            population.append(mask)
        return population


def estimate_stability(
    X: pd.DataFrame,
    y: pd.Series,
    target_k: int,
    *,
    repeats: int = 24,
    sample_fraction: float = 0.75,
    core_fraction: float = 0.5,
    min_frequency: float = 0.5,
    n_estimators: int = 64,
    random_state: int = 42,
    n_jobs: int = 1,
) -> StabilityProfile:
    """Refit an RF on stratified subsamples of the supplied training data.

    Each class contributes max(1, floor(n_class * sample_fraction)) distinct rows.
    Every subsample votes for exactly k features, breaking importance ties at
    random. The core contains at most floor(k * core_fraction) frequent features
    with positive-importance votes meeting the threshold. Count ties resolve
    by name. Frequencies condition on the supplied columns.
    """
    target_k = _integer(target_k, "target_k", 1)
    repeats = _integer(repeats, "repeats", 2)
    n_estimators = _integer(n_estimators, "n_estimators", 1)
    random_state = _integer(random_state, "random_state", 0)
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, Integral) or n_jobs == 0:
        raise ValueError("n_jobs must be a nonzero integer.")
    for name, value in (
        ("sample_fraction", sample_fraction),
        ("core_fraction", core_fraction),
        ("min_frequency", min_frequency),
    ):
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
            raise ValueError(f"{name} must lie between 0 and 1.")
    if not 0 < sample_fraction < 1:
        raise ValueError("sample_fraction must be strictly between 0 and 1.")
    if core_fraction == 1:
        raise ValueError("core_fraction must be less than 1 to leave a free slot.")
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series) or X.empty:
        raise ValueError("Provide a nonempty feature DataFrame and target Series.")
    if not X.index.equals(y.index):
        raise ValueError("X and y must have the same ordered row index.")
    names = tuple(map(str, X.columns))
    if len(set(names)) != len(names) or not all(names):
        raise ValueError("X must have unique nonempty feature names.")
    if target_k > len(names):
        raise ValueError("target_k cannot exceed the feature count.")
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("X must contain finite numeric values.")
    if y.isna().any() or type_of_target(y) not in ("binary", "multiclass") or y.nunique() < 2:
        raise ValueError("y must have at least two classes and no missing labels.")

    labels, classes = pd.factorize(y)
    groups = [np.flatnonzero(labels == i) for i in range(len(classes))]
    sizes = [max(1, int(len(g) * sample_fraction)) for g in groups]
    rng = np.random.default_rng(random_state)
    counts = np.zeros(len(names), dtype=int)
    positive_votes = np.zeros_like(counts)
    for _ in range(repeats):
        rows = np.concatenate([
            rng.choice(group, size=size, replace=False) for group, size in zip(groups, sizes)
        ])
        rng.shuffle(rows)
        forest = RandomForestClassifier(
            **_RF_PARAMS, n_estimators=n_estimators, n_jobs=int(n_jobs),
            random_state=int(rng.integers(2**31)),
        )
        forest.fit(values[rows], labels[rows])
        order = np.lexsort((rng.permutation(len(names)), -forest.feature_importances_))
        counts[order[:target_k]] += 1
        positive_votes[order[:target_k]] += forest.feature_importances_[order[:target_k]] > 0

    frequencies = counts / repeats
    # Zero-importance fillers keep the Dice denominator fixed but cannot
    # establish membership in the protected set. Selecting all p gives no
    # relative frequency information, so leave that search unconstrained.
    eligible = np.flatnonzero((positive_votes > 0) & (positive_votes / repeats >= min_frequency))
    if target_k == len(names):
        eligible = []
    ranked = sorted(eligible, key=lambda j: (-counts[j], names[j]))
    core = np.zeros(len(names), dtype=bool)
    core[ranked[:int(target_k * core_fraction)]] = True
    for array in (counts, positive_votes, frequencies, core):
        array.setflags(write=False)
    return StabilityProfile(
        feature_names=names, target_k=target_k, counts=counts, positive_votes=positive_votes,
        frequencies=frequencies,
        core_mask=core, repeats=repeats, sample_fraction=float(sample_fraction),
        core_fraction=float(core_fraction), min_frequency=float(min_frequency),
        n_estimators=n_estimators, random_state=random_state, n_jobs=int(n_jobs),
    )
