"""Group and rank candidate predictors using development data only."""
from dataclasses import asdict, dataclass

import pandas as pd

from wrapevofs.consensus import ConsensusConfig, run_consensus_search
from wrapevofs.pareto import ParetoCandidate, _choices, _frontier
from wrapevofs.selectors.grouping import CorrelationGroups, correlation_groups


@dataclass(frozen=True)
class GroupConfig:
    threshold: float = .90
    band_min: int = 5
    band_max: int = 8
    core_size: int = 4
    refit_repeats: int = 20
    sample_fraction: float = .8
    refit_trees: int = 48
    cv_folds: int = 3
    n_estimators: int = 24
    regret_tolerance: float = .01
    random_state: int = 42
    n_jobs: int = 1

    def __post_init__(self):
        if type(self.threshold) not in (float, int) or not 0 < self.threshold <= 1:
            raise ValueError("threshold must be in (0, 1].")
        self.consensus(self.band_max)

    def consensus(self, p):
        options = {name: getattr(self, name) for name in ConsensusConfig.__dataclass_fields__
                   if hasattr(self, name)}
        low, high = min(p, self.band_min), min(p, self.band_max)
        options.update(band_min=low, band_max=high, core_size=min(self.core_size, low - 1),
                       population_size=max(2, high - low + 1), generations=1)
        return ConsensusConfig(**options)


@dataclass(frozen=True)
class GroupSearchResult:
    config: GroupConfig
    grouping: CorrelationGroups
    seeds: tuple[ParetoCandidate, ...]
    seed: ParetoCandidate
    metadata: dict

    def to_dict(self):
        return dict(config=asdict(self.config), grouping=self.grouping.to_dict(),
                    seeds=[s.to_dict() for s in self.seeds], seed=self.seed.to_dict(),
                    metadata=self.metadata)


def run_group_search(X: pd.DataFrame, y: pd.Series, *, config: GroupConfig | None = None):
    """Use one medoid per complete-linkage cluster. Never pad with duplicates."""
    cfg = GroupConfig() if config is None else config
    if not isinstance(cfg, GroupConfig):
        raise TypeError("config must be a GroupConfig")
    groups = correlation_groups(X, threshold=cfg.threshold)
    settings = cfg.consensus(len(groups.representatives))
    result = run_consensus_search(X[list(groups.representatives)], y, config=settings)
    # Small or single-size bands may also have a random second initialization.
    seeds = result.archive[:settings.band_max - settings.band_min + 1]
    front = _frontier(seeds)
    seed = _choices(front, front, None, cfg.regret_tolerance)["band"]
    meta = dict(result.metadata, algorithm="Grouped consensus prefixes",
                effective_band=[settings.band_min, settings.band_max], evaluations=len(seeds))
    return GroupSearchResult(cfg, groups, seeds, seed, meta)
