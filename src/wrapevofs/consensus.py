"""WrapEvoFS v2.2, optional compact NSGA-II search with refitted consensus."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from wrapevofs.pareto import ParetoCandidate, ParetoConfig, ParetoResult, _choices, _frontier
from wrapevofs.selectors.consensus import refit_consensus
from wrapevofs.selectors.nsga2 import evolve


@dataclass(frozen=True)
class ConsensusConfig:
    """Set the reporting interval and the number of protected predictors explicitly."""

    band_min: int = 5
    band_max: int = 8
    core_size: int = 4
    refit_repeats: int = 20
    sample_fraction: float = 0.80
    refit_trees: int = 48
    population_size: int = 16
    generations: int = 6
    cv_folds: int = 3
    n_estimators: int = 24
    regret_tolerance: float = 0.01
    random_state: int = 42
    n_jobs: int = 1

    def __post_init__(self) -> None:
        ParetoConfig(
            band_min=self.band_min, band_max=self.band_max,
            population_size=self.population_size, generations=self.generations,
            cv_folds=self.cv_folds, n_estimators=self.n_estimators,
            stability_repeats=self.refit_repeats, sample_fraction=self.sample_fraction,
            stability_trees=self.refit_trees, regret_tolerance=self.regret_tolerance,
            random_state=self.random_state, n_jobs=self.n_jobs,
        )
        if type(self.core_size) is not int or not 0 <= self.core_size < self.band_min:
            raise ValueError("core_size must be an integer from zero to band_min - 1.")


@dataclass(frozen=True)
class ConsensusResult(ParetoResult):
    """The same archive, choice and save interface as the original v2.2 search."""

    config: ConsensusConfig


def run_consensus_search(
    X: pd.DataFrame, y: pd.Series, *, config: ConsensusConfig | None = None,
) -> ConsensusResult:
    """Fit only on a development partition. No reference or target k is consumed.

    Repeated elimination on training subsamples defines a protected core and
    training reference sets. NSGA-II evolves only the remaining slots. Measure
    reproducibility separately by rerunning the *entire* selection procedure.
    """
    cfg = ConsensusConfig() if config is None else config
    if not isinstance(cfg, ConsensusConfig):
        raise TypeError("config must be a ConsensusConfig.")
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series) or X.empty:
        raise ValueError("Provide a nonempty feature DataFrame and target Series.")
    if not X.index.equals(y.index):
        raise ValueError("X and y must have the same ordered row index.")
    names = tuple(X.columns)
    if not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names):
        raise ValueError("Require unique nonempty string feature names.")
    if len(names) < cfg.band_min:
        raise ValueError("Fewer features than band_min. Choose a feasible interval.")
    labels, classes = pd.factorize(y)
    if y.isna().any() or len(classes) < 2 or np.bincount(labels).min() < cfg.cv_folds:
        raise ValueError("Require complete labels and cv_folds samples in each of two or more classes.")
    upper = min(len(names), cfg.band_max)
    profile = refit_consensus(
        X, y, target_size=upper, repeats=cfg.refit_repeats,
        sample_fraction=cfg.sample_fraction, n_estimators=cfg.refit_trees,
        random_state=cfg.random_state, n_jobs=cfg.n_jobs,
    )
    # The free chromosome uses consensus rank order, including the deterministic
    # tie breaks. Model fitting and mask hashing always use original column order.
    index = {name:i for i, name in enumerate(names)}
    ranked = [index[f] for f in profile.ranked_features]
    core = ranked[:cfg.core_size]
    free = ranked[cfg.core_size:]
    weights = .25 + np.asarray(profile.counts)[free] / cfg.refit_repeats
    values = X.to_numpy(dtype=float)
    ranks = pd.DataFrame(values).rank().to_numpy(copy=True)
    ranks -= ranks.mean(axis=0)
    norms = np.linalg.norm(ranks, axis=0)
    ranks /= np.where(norms == 0, 1, norms)
    splitter = StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    folds = list(splitter.split(values, labels))
    bank = []

    def evaluate(chromosome):
        cols = sorted(core + [free[j] for j in chromosome])
        features = tuple(names[j] for j in cols)
        design = values[:, cols]
        scores = []
        for i, (train, valid) in enumerate(folds):
            forest = RandomForestClassifier(
                class_weight="balanced", max_depth=12, min_samples_leaf=2,
                n_estimators=cfg.n_estimators, random_state=(cfg.random_state+i) % 2**32,
                n_jobs=cfg.n_jobs,
            )
            forest.fit(design[train], labels[train])
            prob = forest.predict_proba(design[valid])
            scores.append(float(roc_auc_score(
                labels[valid], prob[:, 1] if len(classes) == 2 else prob,
                multi_class="ovr", average="macro",
            )))
        redundancy = 0.0
        if len(cols) > 1:
            local = ranks[:, cols]
            a, b = np.triu_indices(len(cols), k=1)
            corr = np.abs((local.T @ local)[a, b]).clip(0, 1)
            constant = norms[cols] == 0
            corr[constant[a] | constant[b]] = 1.0
            redundancy = float(corr.mean())
        mask = np.zeros(len(names), dtype=np.uint8)
        mask[cols] = 1
        candidate = ParetoCandidate(
            features=features, score=float(np.mean(scores)), fold_scores=tuple(scores),
            stability=profile.jaccard(features), redundancy=redundancy,
            mask_hash=hashlib.sha256(mask.tobytes()).hexdigest(),
        )
        bank.append(candidate)
        return candidate.costs

    low, high = cfg.band_min - cfg.core_size, upper - cfg.core_size
    history = evolve(
        len(free), evaluate, min_size=low, max_size=high,
        population_size=cfg.population_size, generations=cfg.generations,
        random_state=cfg.random_state, weights=weights, seed_band=(low, high),
    )
    for row in history:
        row["min_size"] += cfg.core_size
        row["max_size"] += cfg.core_size
    front = _frontier(bank)
    choices = _choices(front, front, None, cfg.regret_tolerance)
    metadata = {
        "method": "WrapEvoFS v2.2", "algorithm": "NSGA-II with a refitted consensus core",
        "feature_names": list(names), "core_features": list(profile.ranked_features[:cfg.core_size]),
        "consensus_features": list(profile.ranked_features[:upper]),
        "selection_counts": np.asarray(profile.counts, dtype=int).tolist(),
        "refit_subsets": [list(s) for s in profile.refit_subsets],
        "evaluations": len(bank), "fallback": False,
        "objectives": ["maximize mean CV macro OvR AUROC", "minimize size",
                       "maximize mean Jaccard to training refit subsets",
                       "minimize mean absolute pairwise Spearman correlation"],
    }
    return ConsensusResult(cfg, tuple(bank), front, front, choices, None, metadata, history)
