"""WrapEvoFS v2.2. Test a single exchange against the unchanged consensus seed."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from wrapevofs.consensus import ConsensusConfig
from wrapevofs.pareto import ParetoCandidate, _choices, _frontier
from wrapevofs.selectors.consensus import refit_consensus
from wrapevofs.selectors.swap_evolution import evolve_swaps


@dataclass(frozen=True)
class SwapConfig(ConsensusConfig):
    """Use the consensus settings for the seed and a separate budget for swaps."""

    population_size: int = 8
    generations: int = 4
    min_gain: float = .005
    max_stability_loss: float = .1
    confirmation_repeats: int = 3
    confirmation_trees: int = 64

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("min_gain", "max_stability_loss"):
            v = getattr(self, name)
            if type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1:
                raise ValueError(f"{name} must be in [0, 1].")
        for name in ("confirmation_repeats", "confirmation_trees"):
            v = getattr(self, name)
            if type(v) is not int or v < (2 if name=="confirmation_repeats" else 1):
                raise ValueError(f"Invalid {name}.")


@dataclass(frozen=True)
class SwapArm:
    archive: tuple[ParetoCandidate, ...]
    history: list[dict]
    proposal: ParetoCandidate
    confirmation: tuple[float, ...]
    accepted: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return dict(archive=[c.to_dict() for c in self.archive], history=self.history,
                    proposal=self.proposal.to_dict(), confirmation=list(self.confirmation),
                    accepted=self.accepted, reason=self.reason)


@dataclass(frozen=True)
class SwapResult:
    config: SwapConfig
    seed: ParetoCandidate
    seeds: tuple[ParetoCandidate, ...]
    core_features: tuple[str, ...]
    refit_subsets: tuple[tuple[str, ...], ...]
    feature_names: tuple[str, ...]
    arms: dict[str, SwapArm]
    seed_confirmation: tuple[float, ...]

    @property
    def choices(self) -> dict[str, ParetoCandidate]:
        return {
            **{k: arm.proposal if arm.accepted else self.seed for k, arm in self.arms.items()},
            "proposal": self.arms["swap"].proposal,
            "random_proposal": self.arms["random_swap"].proposal,
        }

    def to_dict(self) -> dict[str, Any]:
        return dict(method="WrapEvoFS v2.2", config=asdict(self.config), seed=self.seed.to_dict(),
                    seeds=[s.to_dict() for s in self.seeds], core_features=list(self.core_features),
                    refit_subsets=[list(s) for s in self.refit_subsets],
                    feature_names=list(self.feature_names),
                    arms={name:a.to_dict() for name,a in self.arms.items()},
                    choices={name:c.to_dict() for name,c in self.choices.items()},
                    seed_confirmation=list(self.seed_confirmation))

    def save(self, directory: str | Path) -> None:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
        (out/"swap.json").write_text(payload+"\n", encoding="utf-8")
        rows = []
        for method, arm in self.arms.items():
            change = arm.proposal
            rows.append(dict(method=method, accepted=arm.accepted, reason=arm.reason,
                             seed=json.dumps(self.seed.features, ensure_ascii=False),
                             proposed=json.dumps(change.features, ensure_ascii=False),
                             chosen=json.dumps(self.choices[method].features, ensure_ascii=False),
                             score_gain=change.score-self.seed.score,
                             stability_change=change.stability-self.seed.stability,
                             confirmation_gain=np.mean(arm.confirmation)-np.mean(self.seed_confirmation),
                             repeats_improved=sum(b>a for a,b in zip(self.seed_confirmation,arm.confirmation))))
        pd.DataFrame(rows).to_csv(out/"decisions.csv", index=False, encoding="utf-8-sig")


def _decision(cfg, seed, proposal, baseline, confirm):
    if proposal.mask_hash == seed.mask_hash:
        return "no_alternative"
    if proposal.stability < seed.stability - cfg.max_stability_loss:
        return "stability_loss"
    if proposal.score < seed.score + cfg.min_gain:
        return "search_gain"
    if np.mean(confirm) < np.mean(baseline) + cfg.min_gain:
        return "confirmation_gain"
    if sum(b>a for a,b in zip(baseline,confirm)) <= len(baseline)//2:
        return "confirmation_majority"
    return "accepted"


def run_swap_search(
    X: pd.DataFrame, y: pd.Series, *, config: SwapConfig | None = None,
) -> SwapResult:
    """Fit on training rows only, with an equal-budget random control.

    Only the top proposal per arm enters the repeated comparison. The repeats
    reuse training rows, so final evaluation requires separate assessment data.
    """
    cfg = SwapConfig() if config is None else config
    if not isinstance(cfg, SwapConfig):
        raise TypeError("config must be a SwapConfig.")
    if not isinstance(X,pd.DataFrame) or not isinstance(y,pd.Series) or X.empty:
        raise ValueError("Provide a nonempty feature DataFrame and target Series.")
    if not X.index.equals(y.index):
        raise ValueError("X and y must have the same ordered row index.")
    if X.shape[1] < cfg.band_min:
        raise ValueError("Fewer features than band_min.")
    labels, classes = pd.factorize(y)
    if y.isna().any() or len(classes)<2 or np.bincount(labels).min()<cfg.cv_folds:
        raise ValueError("Need complete labels and at least cv_folds samples per class.")
    upper = min(X.shape[1],cfg.band_max)
    profile = refit_consensus(X,y,target_size=upper,repeats=cfg.refit_repeats,
                              sample_fraction=cfg.sample_fraction,n_estimators=cfg.refit_trees,
                              random_state=cfg.random_state,n_jobs=cfg.n_jobs)
    names = profile.feature_names
    positions = {f:i for i,f in enumerate(names)}
    ranked = [positions[f] for f in profile.ranked_features]
    core = profile.ranked_features[:cfg.core_size]
    values = X.to_numpy(dtype=float)
    ranks = pd.DataFrame(values).rank().to_numpy(copy=True)
    ranks -= ranks.mean(axis=0)
    norms = np.linalg.norm(ranks,axis=0)
    ranks /= np.where(norms == 0, 1, norms)

    def splits(seed):
        cv = StratifiedKFold(cfg.cv_folds, shuffle=True, random_state=seed)
        return seed, list(cv.split(values,labels))

    search_folds = splits(cfg.random_state)
    confirmation_folds = [splits((cfg.random_state+10000*(i+1)) % 2**32)
                          for i in range(cfg.confirmation_repeats)]

    def cv_scores(cols, split, trees):
        seed_value, folds = split
        design = values[:,cols]
        scores = []
        for i,(train,valid) in enumerate(folds):
            forest = RandomForestClassifier(
                class_weight="balanced", max_depth=12, min_samples_leaf=2,
                n_estimators=trees, random_state=(seed_value+i)%2**32, n_jobs=cfg.n_jobs,
            )
            forest.fit(design[train],labels[train])
            prob = forest.predict_proba(design[valid])
            scores.append(float(roc_auc_score(labels[valid],prob[:,1] if len(classes)==2 else prob,
                                             multi_class="ovr",average="macro")))
        return tuple(scores)

    @lru_cache(maxsize=None)
    def candidate(cols):
        features = tuple(names[i] for i in cols)
        scores = cv_scores(cols,search_folds,cfg.n_estimators)
        red = 0.
        if len(cols)>1:
            local = ranks[:,cols]
            a,b = np.triu_indices(len(cols),k=1)
            pairs = np.abs((local.T @ local)[a,b]).clip(0,1)
            constant = norms[list(cols)]==0
            pairs[constant[a] | constant[b]] = 1.0
            red = float(pairs.mean())
        mask = np.zeros(len(names),dtype=np.uint8)
        mask[list(cols)]=1
        return ParetoCandidate(features,float(np.mean(scores)),scores,profile.jaccard(features),red,
                               hashlib.sha256(mask.tobytes()).hexdigest())

    @lru_cache(maxsize=None)
    def confirm(features):
        cols = tuple(positions[f] for f in features)
        return tuple(float(np.mean(cv_scores(cols, split, cfg.confirmation_trees)))
                     for split in confirmation_folds)

    seeds = tuple(candidate(tuple(sorted(ranked[:s]))) for s in range(cfg.band_min,upper+1))
    front = _frontier(seeds)
    seed = _choices(front,front,None,cfg.regret_tolerance)["band"]
    current = {positions[f] for f in seed.features}
    removable = tuple(positions[f] for f in seed.features if f not in core)
    additions = tuple(j for j in range(len(names)) if j not in current)
    baseline = confirm(seed.features)
    arms = {}
    for name in ["swap","random_swap"]:
        bank = []

        def evaluate(pair):
            drop, add = pair
            cols = tuple(sorted((current-{drop}) | {add}))
            item = candidate(cols)
            bank.append(item)
            return -item.score,-item.stability,item.redundancy

        history = evolve_swaps(
            removable,additions,evaluate,population_size=cfg.population_size,
            generations=cfg.generations,random_state=cfg.random_state,uniform=name=="random_swap",
        )
        eligible = [c for c in bank if c.stability>=seed.stability-cfg.max_stability_loss]
        proposal = min(eligible or bank, key=lambda c:(-c.score,-c.stability,c.redundancy,c.mask_hash),
                       default=seed)
        checked = confirm(proposal.features)
        reason = _decision(cfg,seed,proposal,baseline,checked)
        arms[name] = SwapArm(tuple(bank),history,proposal,checked,reason=="accepted",reason)
    return SwapResult(cfg,seed,seeds,core,profile.refit_subsets,names,arms,baseline)
