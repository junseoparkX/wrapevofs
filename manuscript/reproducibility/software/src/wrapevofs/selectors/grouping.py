"""Training-only Spearman groups and agreement across fitted partitions."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from math import fsum
from numbers import Real

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


@dataclass(frozen=True)
class CorrelationGroups:
    """A partition whose groups correspond positionally to the representatives."""

    representatives: tuple[str, ...]
    groups: tuple[tuple[str, ...], ...]
    threshold: float = 0.90

    @cached_property
    def _ids(self) -> dict[str, int]:
        return {feature: i for i, group in enumerate(self.groups) for feature in group}

    def _id(self, feature: str) -> int | str:
        # Integer group IDs cannot collide with an unseen string feature name.
        return self._ids.get(feature, feature)

    def group_jaccard(self, a: Iterable[str], b: Iterable[str]) -> float:
        """Jaccard of occupied groups, counting each group at most once per set."""
        left, right = {self._id(f) for f in a}, {self._id(f) for f in b}
        union = left | right
        return len(left & right) / len(union) if union else 1.0

    def to_dict(self) -> dict:
        return dict(representatives=list(self.representatives),
                    groups=[list(group) for group in self.groups], threshold=self.threshold)


def correlation_groups(X: pd.DataFrame, *, threshold: float = 0.90) -> CorrelationGroups:
    """Group screened training predictors by complete linkage on 1 - |Spearman|.

    Fit this partition inside each training fold. All pairs in a group must
    reach the threshold. Constant columns remain separate singletons. The
    medoid maximizes mean absolute correlation with other members. Canonical
    name order resolves linkage and medoid ties, while the output follows
    the original column order of the representatives.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1].")
    if not isinstance(X, pd.DataFrame) or X.empty or len(X) < 2:
        raise ValueError("Provide a nonempty training DataFrame with at least two rows.")
    names = tuple(X.columns)
    if len(set(names)) != len(names) or not all(isinstance(s, str) and s for s in names):
        raise ValueError("X must have unique nonempty string feature names.")
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("X must contain finite numeric values.")

    variable = values.max(axis=0) != values.min(axis=0)
    active = sorted(np.flatnonzero(variable), key=names.__getitem__)
    by_medoid = {name: (name,) for name in names}
    if len(active) >= 2:
        corr = pd.DataFrame(values[:, active]).corr(method="spearman").abs().to_numpy()
        distances = squareform(1 - corr.clip(0, 1), checks=False)
        labels = fcluster(linkage(distances, method="complete"),
                          t=1 - float(threshold), criterion="distance")
        clusters = defaultdict(list)
        for i, label in enumerate(labels):
            clusters[label].append(i)
        for members in clusters.values():
            if len(members) == 1:
                continue
            # Equal denominators and unit diagonals leave the medoid unchanged.
            best = max(members, key=lambda i: fsum(corr[i, members]))
            group = tuple(names[active[i]] for i in members)
            for name in group:
                del by_medoid[name]
            by_medoid[names[active[best]]] = group
    reps = tuple(name for name in names if name in by_medoid)
    return CorrelationGroups(reps, tuple(by_medoid[name] for name in reps), float(threshold))


def paired_group_jaccard(
    a: Iterable[str], b: Iterable[str], first: CorrelationGroups, second: CorrelationGroups,
) -> float:
    """One-to-one agreement requiring both training partitions to allow a match.

    Exact names always match. Any other pair must share a group in *both*
    partitions. The graph splits into complete bipartite components keyed by
    the two group IDs, so the smaller side of each component gives its exact
    maximum matching cardinality. An unseen feature only matches its own name.
    """
    def components(features):
        return Counter((first._id(f), second._id(f)) for f in set(features))

    left, right = components(a), components(b)
    matched = sum((left & right).values())
    union = sum(left.values()) + sum(right.values()) - matched
    return matched / union if union else 1.0
