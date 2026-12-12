"""Synthetic checks of training-only grouping and paired feature agreement."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from wrapevofs.locking import jaccard
from wrapevofs.selectors.grouping import (
    CorrelationGroups, correlation_groups, paired_group_jaccard,
)


def _chain():
    center = np.arange(11)
    a, b = center.copy(), center.copy()
    a[[0, 3]] = a[[3, 0]]
    b[[7, 10]] = b[[10, 7]]
    # Each endpoint correlates .918 with center, but only .836 with its peer.
    return pd.DataFrame({"b": b, "fixed": 1, "z": center, "a": a})


def test_medoid_wins_over_alphabetic_and_follows_input_order():
    X = _chain()
    groups = correlation_groups(X, threshold=.8)
    assert groups.representatives == ("fixed", "z")
    assert groups.groups == (("fixed",), ("a", "b", "z"))
    reordered = correlation_groups(X[["b", "z", "fixed", "a"]], threshold=.8)
    assert reordered.representatives == ("z", "fixed")
    assert reordered.groups == groups.groups[::-1]
    assert json.loads(json.dumps(groups.to_dict(), allow_nan=False)) == {
        "representatives": ["fixed", "z"], "groups": [["fixed"], ["a", "b", "z"]],
        "threshold": .8,
    }


def test_complete_linkage_breaks_chains_and_resolves_linkage_ties_by_name():
    X = _chain()
    part = correlation_groups(X)
    permuted = correlation_groups(X.iloc[::-1, ::-1])
    assert set(part.groups) == set(permuted.groups)
    assert sorted(map(len, part.groups)) == [1, 1, 2]
    assert not any({"a", "b"} <= set(g) for g in part.groups)
    assert part.group_jaccard(["a"], ["b"]) == 0


def test_negative_spearman_constant_singletons_and_medoid_ties():
    X = pd.DataFrame({"z": [1, 2, 2, 8], "same": 1, "a": [4, 1, 1, -1], "also": 1})
    partition = correlation_groups(X, threshold=1)
    assert partition.representatives == ("same", "a", "also")
    assert partition.groups == (("same",), ("a", "z"), ("also",))
    assert correlation_groups(X[["same", "also"]]).groups == (("same",), ("also",))
    assert correlation_groups(X[["z"]]).groups == (("z",),)
    assert partition.group_jaccard(["a", "z"], ["a"]) == 1
    assert partition.group_jaccard([], []) == 1
    assert partition.group_jaccard(["a", "t"], ["z", "u"]) == 1 / 3
    assert jaccard(["a"], ["z"]) == 0


def test_paired_requires_both_partitions_and_disallows_double_counting():
    first = CorrelationGroups(("a", "d"), (("a", "b", "c"), ("d",)))
    second = CorrelationGroups(("a", "c"), (("a", "b"), ("c", "d")))
    assert paired_group_jaccard(["a"], ["b"], first, second) == 1
    assert paired_group_jaccard(["a"], ["c"], first, second) == 0
    assert paired_group_jaccard(["c"], ["d"], first, second) == 0
    assert paired_group_jaccard(["a", "b"], ["b"], first, second) == .5
    assert paired_group_jaccard(["x"], ["x"], first, second) == 1
    assert paired_group_jaccard(["x"], ["y"], first, second) == 0
    assert paired_group_jaccard([], [], first, second) == 1
    assert paired_group_jaccard([], ["a"], first, second) == 0
    missing = CorrelationGroups(("c",), (("c", "d"),))
    assert paired_group_jaccard(["a"], ["b"], first, missing) == 0
    assert paired_group_jaccard(["a"], ["a"], first, missing) == 1


def test_paired_matches_independent_bipartite_solver_and_is_symmetric():
    rng = np.random.default_rng(12)
    names = list("abcdefghijklm")
    for _ in range(40):
        ids = rng.integers(0, 3, (2, len(names)))
        partitions = []
        for row in ids:
            groups = tuple(tuple(f for f, k in zip(names, row) if k == n) for n in np.unique(row))
            partitions.append(CorrelationGroups(tuple(g[0] for g in groups), groups))
        a, b = (rng.choice(len(names), size=n, replace=False) for n in (6, 8))
        edges = (ids[:, a, None] == ids[:, None, b]).all(axis=0)
        matches = maximum_bipartite_matching(csr_matrix(edges))
        count = int((matches >= 0).sum())
        expected = count / (len(a) + len(b) - count)
        left, right = [names[i] for i in a], [names[i] for i in b]
        assert paired_group_jaccard(left, right, *partitions) == expected
        assert paired_group_jaccard(right, left, *partitions[::-1]) == expected


@pytest.mark.parametrize("threshold", [0, -.1, 1.1, np.inf, np.nan, True, "0.9"])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        correlation_groups(_chain(), threshold=threshold)


def test_invalid_features():
    X = _chain()
    for bad in [X.to_numpy(), X.iloc[:1], X.iloc[:, :0], X.assign(a=np.inf), X.assign(b=np.nan),
                X.rename(columns={"a": "b"}), X.rename(columns={"z": ""}), X.rename(columns={"z": 1})]:
        with pytest.raises(ValueError):
            correlation_groups(bad)
