"""Experimental WrapEvoFS v2.2 group-aware adaptive search and representative lock."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from wrapevofs.config import LockingConfig
from wrapevofs.group_search import GroupConfig, GroupSearchResult, run_group_search
from wrapevofs.locking import lock_representative_run, score_candidate_feature_sets
from wrapevofs.pareto import ParetoCandidate, _choices, _frontier
from wrapevofs.selectors.consensus import ConsensusProfile
from wrapevofs.selectors.nsga2 import evolve
from wrapevofs.selectors.swap_evolution import evolve_swaps


@dataclass(frozen=True)
class AdaptiveConfig(GroupConfig):
    """Fixed training-only policy. Five search seeds share one split and lock seed."""
    expand_below: float = .35
    retain_at: float = .55
    score_floor: float = .90
    diversify_at: float = .50
    population_size: int = 4
    generations: int = 3
    locking_trees: int = 64
    locking_seed: int = 342

    def __post_init__(self):
        if type(self.band_min) is not int or type(self.band_max) is not int or self.band_min > self.band_max:
            raise ValueError("Require an ordered integer band.")
        super().__post_init__()
        for value in (self.expand_below, self.retain_at, self.score_floor, self.diversify_at):
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError("Policy thresholds must lie in [0, 1].")
        if self.expand_below > self.retain_at:
            raise ValueError("Stability thresholds are inverted.")
        for n, low in ((self.population_size, 2), (self.generations, 1), (self.locking_trees, 1)):
            if type(n) is not int or n < low:
                raise ValueError("Invalid search budget.")
        if type(self.locking_seed) is not int or not 0 <= self.locking_seed < 2**32:
            raise ValueError("Invalid locking_seed.")


@dataclass(frozen=True)
class AdaptiveResult:
    config: AdaptiveConfig
    grouped: GroupSearchResult
    mode: str
    bank: tuple[dict, ...]
    locks: dict[str, int]
    archive: tuple[ParetoCandidate, ...]
    traces: tuple[dict, ...]

    @property
    def selected_features(self):
        return tuple(self.bank[self.locks["regret_constrained_medoid"]]["features"])

    @property
    def frontier(self):
        return _frontier(self.archive)

    def to_dict(self):
        front = self.frontier
        return dict(self.grouped.to_dict(), config=asdict(self.config),
                    mode=self.mode, bank=list(self.bank), locks=self.locks,
                    selected_features=list(self.selected_features),
                    archive=[c.to_dict() for c in self.archive],
                    frontier=[c.mask_hash for c in front],
                    choices={k: c.to_dict() if c else None for k, c in
                             _choices(front, front, None, self.config.regret_tolerance).items()},
                    traces=list(self.traces))

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "adaptive.json").write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")


def _mode(seed, cfg):
    if seed.redundancy >= cfg.diversify_at:
        return "diversify"
    if seed.stability < cfg.expand_below:
        return "expand"
    if seed.stability >= cfg.retain_at and seed.score >= cfg.score_floor:
        return "retain"
    return "exchange"


def _evaluator(X, y, cfg, grouped):
    names = grouped.grouping.representatives
    meta = grouped.metadata
    profile = ConsensusProfile(names, tuple(map(tuple, meta["refit_subsets"])),
                               tuple(meta["consensus_features"]), np.array(meta["selection_counts"]))
    labels, classes = pd.factorize(y)
    values = X[list(names)].to_numpy(dtype=float)
    cv = StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    folds = list(cv.split(values, labels))
    corr = pd.DataFrame(values).corr(method="spearman").abs().fillna(1.).to_numpy().clip(0, 1)
    cache = {s.features: s for s in grouped.seeds}

    def assess(cols):
        cols = sorted(cols)
        features = tuple(names[i] for i in cols)
        if features not in cache:
            design = values[:, cols]
            scores = []
            for i, (train, valid) in enumerate(folds):
                model = RandomForestClassifier(
                    n_estimators=cfg.n_estimators, random_state=(cfg.random_state+i) % 2**32,
                    max_depth=12, min_samples_leaf=2, class_weight="balanced", n_jobs=cfg.n_jobs)
                model.fit(design[train], labels[train])
                prob = model.predict_proba(design[valid])
                scores.append(float(roc_auc_score(
                    labels[valid], prob[:, 1] if len(classes) == 2 else prob,
                    multi_class="ovr", average="macro")))
            pairs = corr[np.ix_(cols, cols)][np.triu_indices(len(cols), 1)]
            mask = np.zeros(len(names), dtype=np.uint8)
            mask[cols] = 1
            cache[features] = ParetoCandidate(
                features, float(np.mean(scores)), tuple(scores), profile.jaccard(features),
                float(pairs.mean()) if pairs.size else 0., hashlib.sha256(mask.tobytes()).hexdigest())
        return cache[features]
    return assess, cache, corr


def _lock(X, y, masks, cfg):
    run_seeds = {i: cfg.locking_seed for i in masks}
    settings = dict(cv_folds=cfg.cv_folds, random_state=cfg.locking_seed,
                    locking_metric="macro_ovr_auroc")
    candidates = score_candidate_feature_sets(
        X, y, masks, n_jobs=cfg.n_jobs, run_seeds=run_seeds, **settings,
        rf_params=dict(n_estimators=cfg.locking_trees, class_weight="balanced",
                       max_depth=12, min_samples_leaf=2, bootstrap=True))
    locks = {}
    for key, k in (("highest_locking_score", 1), ("legacy_top3_medoid", 3),
                   ("unrestricted_medoid", 5), ("regret_constrained_medoid", None)):
        strategy = "top_k_jaccard_medoid" if k else key
        config = LockingConfig(enabled=True, strategy=strategy, top_k=k or 3,
                               regret_tolerance=cfg.regret_tolerance, **settings)
        locks[key] = int(lock_representative_run(candidates, config).selected_run_id)
    bank = tuple(dict(run_id=c.run_id, seed=(cfg.random_state+c.run_id) % 2**32,
                      features=list(c.features), score=c.locking_score,
                      folds=list(c.fold_locking_scores)) for c in candidates)
    return bank, locks


def run_adaptive_search(
    X: pd.DataFrame, y: pd.Series, *, config: AdaptiveConfig | None = None,
) -> AdaptiveResult:
    """Fit on one development partition. No RFECV target or validation input.

    Training scores choose a search mode and a representative. They do not
    estimate generalization. Rerun screening and selection in each outer fit.
    """
    cfg = AdaptiveConfig() if config is None else config
    if not isinstance(cfg, AdaptiveConfig):
        raise TypeError("config must be an AdaptiveConfig")
    grouped = run_group_search(X, y, config=cfg)
    seed, meta = grouped.seed, grouped.metadata
    names = grouped.grouping.representatives
    idx = {f: i for i, f in enumerate(names)}
    chosen = {idx[f] for f in seed.features}
    core = [idx[f] for f in meta["core_features"]]
    mode = _mode(seed, cfg)
    low, high = meta["effective_band"]
    pool = tuple(i for i in range(len(names)) if i not in chosen)
    assess, cache, corr = _evaluator(X, y, cfg, grouped)
    removable = tuple(sorted(chosen.difference(core)))
    if mode == "diversify" and len(chosen) > 1:
        # Target a member of the most correlated pair, even inside the core.
        from itertools import combinations
        removable = max(combinations(sorted(chosen), 2), key=lambda ab: corr[ab])
    traces, masks = [], {}
    for i in range(5):
        opts = dict(population_size=cfg.population_size, generations=cfg.generations,
                    random_state=(cfg.random_state + i) % 2**32)
        seen = {seed.mask_hash: seed}
        history = []

        def propose(cols):
            candidate = assess(cols)
            seen[candidate.mask_hash] = candidate
            return candidate.costs

        if mode == "expand":
            fixed = core[:len(core)//2]
            free = [j for j in range(len(names)) if j not in fixed]
            weights = .25 + np.array(meta["selection_counts"])[free] / cfg.refit_repeats
            bounds = low-len(fixed), high-len(fixed)
            history = evolve(len(free), lambda c: propose(fixed + [free[j] for j in c]),
                             min_size=bounds[0], max_size=bounds[1], weights=weights,
                             seed_band=bounds, **opts)
        elif mode in ("exchange", "diversify") and pool:
            history = evolve_swaps(removable, pool,
                                   lambda pair: propose((chosen - {pair[0]}) | {pair[1]}), **opts)
        front = _frontier(tuple(seen.values()))
        near = [c for c in front if c.score >= max(v.score for v in front) - cfg.regret_tolerance]
        if mode == "diversify":
            pick = min(near, key=lambda c: (c.redundancy, -c.stability, -c.score, c.mask_hash))
        else:
            pick = _choices(front, front, None, cfg.regret_tolerance)["band"]
        masks[i] = pick.features
        traces.append(dict(run_id=i, history=history, visited=list(seen), selected=pick.mask_hash))
    bank, locks = _lock(X, y, masks, cfg)
    return AdaptiveResult(cfg, grouped, mode, bank, locks, tuple(cache.values()), tuple(traces))
