"""WrapEvoFS v2.2. Four-objective search on a development partition."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from math import ceil, isfinite
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.multiclass import type_of_target

from wrapevofs.selectors.nsga2 import evolve, nondominated_fronts
from wrapevofs.selectors.stability import estimate_stability


@dataclass(frozen=True)
class ParetoConfig:
    """Fixed, RFECV-independent search bounds and reporting preferences."""

    min_size: int = 1
    max_size: int = 20
    band_min: int = 5
    band_max: int = 8
    population_size: int = 16
    generations: int = 6
    cv_folds: int = 3
    n_estimators: int = 24
    stability_repeats: int = 24
    stability_trees: int = 64
    sample_fraction: float = 0.75
    importance_fraction: float = 0.20
    regret_tolerance: float = 0.01
    random_state: int = 42
    n_jobs: int = 1

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            if key in ("sample_fraction", "importance_fraction", "regret_tolerance"):
                if type(value) not in (float, int) or not isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"{key} must be in [0, 1].")
            elif type(value) is not int:
                raise ValueError(f"{key} must be an integer.")
            elif key == "n_jobs":
                if not value:
                    raise ValueError("n_jobs must be nonzero.")
            elif key == "random_state":
                if not 0 <= value < 2**32:
                    raise ValueError("random_state must be a 32-bit unsigned integer.")
            elif value < (2 if key in ("population_size", "cv_folds", "stability_repeats") else 1):
                raise ValueError(f"Invalid {key}.")
        if self.min_size > self.max_size or self.band_min > self.band_max:
            raise ValueError("Size bounds must be ordered.")
        if not 0 < self.sample_fraction < 1 or self.importance_fraction == 0:
            raise ValueError("Require 0 < sample_fraction < 1 and importance_fraction > 0.")


@dataclass(frozen=True)
class ParetoCandidate:
    features: tuple[str, ...]
    score: float
    fold_scores: tuple[float, ...]
    stability: float
    redundancy: float
    mask_hash: str

    @property
    def size(self) -> int:
        return len(self.features)

    @property
    def costs(self) -> tuple[float, int, float, float]:
        return -self.score, self.size, -self.stability, self.redundancy

    def to_dict(self) -> dict[str, Any]:
        return dict(asdict(self), features=list(self.features), size=self.size,
                    fold_scores=list(self.fold_scores))


@dataclass(frozen=True)
class ParetoResult:
    config: ParetoConfig
    archive: tuple[ParetoCandidate, ...]
    frontier: tuple[ParetoCandidate, ...]
    band_frontier: tuple[ParetoCandidate, ...]
    choices: dict[str, ParetoCandidate | None]
    reference: ParetoCandidate | None
    metadata: dict[str, Any]
    history: list[dict]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "archive": [c.to_dict() for c in self.archive],
            "frontier": [c.to_dict() for c in self.frontier],
            "band_frontier": [c.to_dict() for c in self.band_frontier],
            "choices": {k: c.to_dict() if c else None for k, c in self.choices.items()},
            "reference": self.reference.to_dict() if self.reference else None,
            "metadata": self.metadata,
            "history": self.history,
        }

    def save(self, directory: str | Path) -> None:
        """Write a machine-readable record and a table of all sampled subsets."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
        (out / "pareto.json").write_text(payload + "\n", encoding="utf-8")
        rows = []
        for c in self.archive + ((self.reference,) if self.reference else ()):
            rows.append(dict(
                **{k: v for k, v in c.to_dict().items() if k not in ("features", "fold_scores")},
                features=json.dumps(c.features, ensure_ascii=False),
                fold_scores=json.dumps(c.fold_scores), reference=c is self.reference,
                frontier=c in self.frontier, band_frontier=c in self.band_frontier,
                choices=",".join(k for k, selected in self.choices.items() if selected is c),
            ))
        pd.DataFrame(rows).to_csv(out / "candidates.csv", index=False, encoding="utf-8-sig")


def _frontier(bank: Sequence[ParetoCandidate]) -> tuple[ParetoCandidate, ...]:
    if not bank:
        return ()
    first = nondominated_fronts(np.asarray([c.costs for c in bank], dtype=float))[0]
    return tuple(bank[i] for i in first)


def _choices(front, band, reference, tolerance):
    def stable(c):
        return -c.stability, c.redundancy, -c.score, c.size, c.mask_hash

    def near_best(items):
        threshold = max(c.score for c in items) - tolerance
        return [c for c in items if c.score >= threshold]

    near = near_best(front)
    guarded = None
    if reference is not None:
        eligible = [c for c in band if c.size < reference.size
                    and c.score >= reference.score - tolerance
                    and c.stability >= reference.stability]
        guarded = min(eligible, key=stable, default=reference)
    return {
        "predictive": min(front, key=lambda c: (-c.score, *stable(c))),
        "compact": min(near, key=lambda c: (c.size, *stable(c))),
        "stable": min(near, key=stable),
        "diverse": min(near, key=lambda c: (c.redundancy, *stable(c))),
        "band": min(near_best(band), key=stable) if band else None,
        "guarded": guarded,
    }


def run_pareto_search(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    config: ParetoConfig | None = None,
    reference_features: Sequence[str] | None = None,
) -> ParetoResult:
    """Search training data only. Optional comparator is scored after evolution.

    Cross-validation scores guide development. Repeat the full procedure,
    including upstream screening, inside outer training folds for assessment.
    """
    cfg = ParetoConfig() if config is None else config
    if not isinstance(cfg, ParetoConfig):
        raise TypeError("config must be a ParetoConfig.")
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series) or X.empty:
        raise ValueError("Provide a nonempty feature DataFrame and target Series.")
    if not X.index.equals(y.index):
        raise ValueError("X and y must have the same ordered row index.")
    names = tuple(X.columns)
    p = len(names)
    if not all(isinstance(n, str) and n for n in names) or len(set(names)) != p:
        raise ValueError("Require unique nonempty string column names.")
    if p < cfg.min_size:
        raise ValueError("min_size exceeds the available feature count.")
    if y.isna().any() or type_of_target(y) not in ("binary", "multiclass"):
        raise ValueError("Require classification labels without missing values.")
    labels, classes = pd.factorize(y)
    if len(classes) < 2 or np.bincount(labels).min() < cfg.cv_folds:
        raise ValueError("Require at least two classes with cv_folds samples each.")
    ref = None
    if reference_features is not None:
        if isinstance(reference_features, str):
            raise ValueError("reference_features must be a sequence of names.")
        ref = tuple(reference_features)
        if not ref or len(set(ref)) != len(ref) or not set(ref).issubset(names):
            raise ValueError("reference_features must be unique, nonempty and present in X.")

    votes = estimate_stability(
        X, y, ceil(p * cfg.importance_fraction), repeats=cfg.stability_repeats,
        sample_fraction=cfg.sample_fraction, core_fraction=0, n_estimators=cfg.stability_trees,
        random_state=cfg.random_state, n_jobs=cfg.n_jobs,
    )
    freq = votes.positive_votes / votes.repeats
    values = X.to_numpy(dtype=float)
    ranks = pd.DataFrame(values).rank().to_numpy(copy=True)
    ranks -= ranks.mean(axis=0)
    norms = np.linalg.norm(ranks, axis=0)
    ranks /= np.where(norms == 0, 1, norms)
    splitter = StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    folds = list(splitter.split(values, labels))

    def score(cols: tuple[int, ...]) -> ParetoCandidate:
        design = values[:, cols]
        aucs = []
        for i, (train, valid) in enumerate(folds):
            forest = RandomForestClassifier(
                class_weight="balanced", max_depth=12, min_samples_leaf=2,
                n_estimators=cfg.n_estimators, random_state=(cfg.random_state + i) % 2**32,
                n_jobs=cfg.n_jobs,
            )
            forest.fit(design[train], labels[train])
            prob = forest.predict_proba(design[valid])
            aucs.append(float(roc_auc_score(
                labels[valid], prob[:, 1] if len(classes) == 2 else prob,
                multi_class="ovr", average="macro",
            )))
        redundancy = 0.0
        if len(cols) > 1:
            # Compute only the correlations needed by this subset.
            local = ranks[:, cols]
            a, b = np.triu_indices(len(cols), k=1)
            correlations = np.abs((local.T @ local)[a, b]).clip(0, 1)
            constant = norms[list(cols)] == 0
            correlations[constant[a] | constant[b]] = 1.0
            redundancy = float(correlations.mean())
        mask = np.zeros(p, dtype=np.uint8)
        mask[list(cols)] = 1
        return ParetoCandidate(
            features=tuple(names[j] for j in cols),
            score=float(np.mean(aucs)), fold_scores=tuple(aucs),
            stability=float(freq[list(cols)].mean()), redundancy=redundancy,
            mask_hash=hashlib.sha256(mask.tobytes()).hexdigest(),
        )

    bank = []

    def evaluate(cols):
        candidate = score(cols)
        bank.append(candidate)
        return candidate.costs

    history = evolve(
        p, evaluate, min_size=cfg.min_size, max_size=min(cfg.max_size, p),
        population_size=cfg.population_size, generations=cfg.generations,
        random_state=cfg.random_state, weights=0.25 + freq,
        seed_band=(cfg.band_min, cfg.band_max),
    )
    front = _frontier(bank)
    band = _frontier([c for c in bank if cfg.band_min <= c.size <= cfg.band_max])
    reference = score(tuple(sorted(names.index(n) for n in ref))) if ref else None
    choices = _choices(front, band, reference, cfg.regret_tolerance)
    metadata = {
        "method": "WrapEvoFS v2.2", "algorithm": "NSGA-II",
        "feature_names": list(names), "positive_frequencies": freq.tolist(),
        "importance_top_n": votes.target_k, "evaluations": len(bank),
        "fallback": reference is not None and choices["guarded"] is reference,
        "objectives": ["maximize mean CV macro OvR AUROC", "minimize size",
                       "maximize mean positive selection frequency",
                       "minimize mean absolute pairwise Spearman correlation"],
    }
    return ParetoResult(cfg, tuple(bank), front, band, choices, reference, metadata, history)
