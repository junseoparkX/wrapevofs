from dataclasses import replace
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from wrapevofs.selectors import consensus


def _data():
    X = pd.DataFrame(np.arange(14 * 9).reshape(14, 9), columns=list("ihgfedcba"))
    y = pd.Series(["x"] * 8 + ["y"] * 4 + ["z"] * 2)
    return X, y


def test_stratified_elimination_path_and_final_importance(monkeypatch):
    calls = []

    class Forest:
        def __init__(self, **settings):
            assert settings["class_weight"] == "balanced"
            assert settings["max_depth"] == 12 and settings["min_samples_leaf"] == 2
            assert settings["n_estimators"] == 3

        def fit(self, X, y):
            rows = tuple(X[:, 0] // 9)
            assert len(set(rows)) == len(rows)
            np.testing.assert_array_equal(np.bincount(y), [6, 3, 1])
            p = X.shape[1]
            calls.append((rows, p))
            # Earlier rounds favor 'a', only the final fit favors 'b'.
            self.feature_importances_ = np.array([0.8, 0.2]) if p == 2 else np.arange(p)
            return self

    monkeypatch.setattr(consensus, "RandomForestClassifier", Forest)
    profile = consensus.refit_consensus(*_data(), target_size=2, repeats=3, n_estimators=3)
    assert [p for _, p in calls] == [9, 5, 3, 2] * 3
    for i in range(0, len(calls), 4):
        assert len({rows for rows, _ in calls[i:i + 4]}) == 1
    assert len({rows for rows, _ in calls}) > 1
    assert profile.refit_subsets == (("b", "a"),) * 3
    assert profile.ranked_features == tuple("bacdefghi")
    np.testing.assert_array_equal(profile.counts, [0] * 7 + [3, 3])
    assert profile.jaccard(["a", "b"]) == 1
    assert profile.jaccard([]) == 0


def test_reproducible_random_ties_and_immutable_counts():
    X, y = _data()
    X[:] = 0
    args = dict(target_size=3, n_estimators=1, repeats=7, random_state=55)
    a = consensus.refit_consensus(X, y, **args)
    b = consensus.refit_consensus(X, y, **args)
    assert a.refit_subsets == b.refit_subsets
    assert len(set(a.refit_subsets)) > 1
    assert a.counts.dtype.kind == "i" and not a.counts.flags.writeable
    counts = {name: sum(name in subset for subset in a.refit_subsets) for name in X}
    assert sum(counts.values()) == 21
    assert a.ranked_features == tuple(sorted(X, key=lambda name: (-counts[name], name)))
    np.testing.assert_array_equal(a.counts, list(counts.values()))
    for subset in a.refit_subsets:
        assert tuple(name for name in X if name in subset) == subset


def test_exact_mean_jaccard_invariant_to_order_and_different_candidate_sizes():
    subsets = (("a", "b"), ("c", "d"), ("b", "c"), ("b", "d"))
    profile = consensus.ConsensusProfile(
        tuple("abcd"), subsets, tuple("bcda"), np.array([1, 3, 2, 2]),
    )
    reversed_profile = replace(profile, refit_subsets=subsets[::-1])
    for chosen in ("", "b", "ab", "abc", "abcd"):
        expected = sum(
            Fraction(len(set(chosen).intersection(s)), len(set(chosen).union(s)))
            for s in subsets
        ) / 4
        assert profile.jaccard(list(chosen)) == float(expected)
        assert reversed_profile.jaccard(tuple(reversed(chosen))) == float(expected)
    for bad in ("abc", ["a", "a"], ["unknown"], [1]):
        with pytest.raises(ValueError):
            profile.jaccard(bad)


def test_all_features_selected_and_label_signal_ranked_first():
    X = pd.DataFrame({"noise": np.ones(40), "signal": [0, 1] * 20})
    y = X["signal"].copy()
    profile = consensus.refit_consensus(X, y, target_size=2, repeats=2, n_estimators=3)
    assert profile.ranked_features == ("signal", "noise")
    assert profile.refit_subsets == (("noise", "signal"),) * 2


@pytest.mark.parametrize("settings", [
    dict(target_size=0), dict(target_size=10), dict(repeats=1), dict(repeats=True),
    dict(sample_fraction=0), dict(sample_fraction=1), dict(sample_fraction=np.nan),
    dict(n_estimators=0), dict(n_jobs=0), dict(random_state=-1),
])
def test_reject_invalid_settings(settings):
    with pytest.raises(ValueError):
        consensus.refit_consensus(*_data(), **settings)


def test_reject_bad_training_inputs():
    X, y = _data()
    bad_inputs = [
        (X.to_numpy(), y), (X.iloc[:0], y), (X, y.iloc[::-1]),
        (X.assign(a=np.inf), y), (X.assign(a=np.nan), y),
        (X.rename(columns={"a": "b"}), y), (X.rename(columns={"a": 1}), y),
        (X, y.mask(y == "z")), (X, pd.Series([0] * 14)),
        (X, pd.Series(np.linspace(0, 1, 14))), (X, pd.Series([0] * 13 + [1])),
    ]
    for bad_X, bad_y in bad_inputs:
        with pytest.raises(ValueError):
            consensus.refit_consensus(bad_X, bad_y, repeats=2, n_estimators=1)
