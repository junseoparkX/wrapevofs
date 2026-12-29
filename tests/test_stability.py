"""Training subsampling, stable core and partial search checks."""

import json

import numpy as np
import pandas as pd
import pytest

from wrapevofs.selectors import stability


def _data():
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 6)), columns=list("bacdef"))
    y = pd.Series([0, 1, 2] * 10)
    X["b"] = y
    return X, y


def test_profile_reproducible_immutable_and_json_safe():
    X, y = _data()
    X.index = y.index = [f"sample_{i}" for i in range(len(y))]
    a = stability.estimate_stability(X, y, 3, repeats=6, n_estimators=4)
    b = stability.estimate_stability(X, y, 3, repeats=6, n_estimators=4)
    text = json.dumps(a.to_dict(), allow_nan=False)
    assert not any(row in text for row in X.index)
    assert json.loads(text) == b.to_dict()
    assert a.counts.sum() == 18 and np.all(a.counts <= 6)
    np.testing.assert_allclose(a.frequencies, a.counts / 6)
    for array in (a.counts, a.frequencies, a.core_mask):
        assert not array.flags.writeable


def test_repeated_stratified_training_and_dice(monkeypatch):
    observed = []
    selections = [[0, 1], [0, 2], [1, 3], [0, 1]]

    class RF:
        def __init__(self, **settings):
            assert settings["class_weight"] == "balanced"
            assert settings["min_samples_leaf"] == 2 and settings["max_depth"] == 12

        def fit(self, X, y):
            # 75% of 8, 4 and 1. The singleton must be retained.
            np.testing.assert_array_equal(np.bincount(y), [6, 3, 1])
            assert len(set(X[:, 0])) == len(y)
            self.feature_importances_ = np.zeros(X.shape[1])
            self.feature_importances_[selections[len(observed)]] = 0.5
            observed.append(tuple(X[:, 0]))
            return self

    monkeypatch.setattr(stability, "RandomForestClassifier", RF)
    X = pd.DataFrame(np.arange(52).reshape(13, 4), columns=list("bacd"))
    y = pd.Series(["x"] * 8 + ["y"] * 4 + ["z"])
    profile = stability.estimate_stability(X, y, 2, repeats=4)
    assert len(observed) == 4 and len(set(observed)) > 1
    assert profile.core_features == ("a",)  # tied counts, named tie break
    assert profile.to_dict()["selection_counts"] == {"b": 3, "a": 3, "c": 1, "d": 1}
    for chosen in ([], [1], [0, 2], [1, 2, 3]):
        mask = np.isin(np.arange(4), chosen)
        expected = np.mean([2 * len(set(chosen) & set(s)) / (2 + len(chosen)) for s in selections])
        assert profile.dice(mask) == pytest.approx(expected)


def test_randomized_importance_ties_no_core_and_single_slot():
    X, y = _data()
    X[:] = 0.
    profile = stability.estimate_stability(X, y, 2, repeats=12, n_estimators=1, min_frequency=1)
    assert np.count_nonzero(profile.counts) > 2 and not profile.core_mask.any()
    rng = np.random.default_rng(40)
    assert profile.repair(np.zeros(6, dtype=bool), rng).sum() == 1
    single = stability.estimate_stability(X, y, 1, repeats=3, n_estimators=1, min_frequency=0)
    assert not single.core_mask.any()
    assert all(mask.sum() == 1 for mask in single.initial_population(5, rng))


def test_random_tie_fillers_cannot_create_a_protected_set():
    X, y = _data()
    X[:] = 0.0
    profile = stability.estimate_stability(X, y, 4, repeats=5, n_estimators=2)
    assert profile.counts.sum() == 20
    assert not profile.positive_votes.any()
    assert not profile.core_mask.any()
    assert sum(profile.to_dict()["positive_selection_counts"].values()) == 0


@pytest.mark.parametrize("k", [2, 4, 6])
def test_population_and_repair_preserve_core_and_allow_shrinking(k):
    profile = stability.estimate_stability(*_data(), k, repeats=3, n_estimators=2, min_frequency=0)
    rng = np.random.default_rng(3)
    assert profile.core_mask.sum() == (0 if k == 6 else k // 2)
    population = profile.initial_population(20, rng)
    assert len(population) == 20
    for member in population:
        assert member.dtype == bool and member.sum() == k
        assert member[profile.core_mask].all()
    original = np.ones(6, dtype=bool)
    child = profile.repair(original, rng)
    assert child[profile.core_mask].all() and child.sum() == k
    assert original.all() and not np.shares_memory(original, child)
    repaired = profile.repair(np.zeros(6, dtype=bool), rng)
    if k == 6:
        assert repaired.sum() == 1
    else:
        np.testing.assert_array_equal(repaired, profile.core_mask)
    with pytest.raises(ValueError, match="population_size"):
        profile.initial_population(1, rng)
    for bad in ([0, 1], [2] * 6, [[1] * 6]):
        with pytest.raises(ValueError, match="mask"):
            profile.dice(bad)
        with pytest.raises(ValueError, match="mask"):
            profile.repair(bad, rng)


@pytest.mark.parametrize("name,value", [
    ("sample_fraction", 0), ("sample_fraction", 1), ("sample_fraction", np.nan),
    ("core_fraction", -1), ("core_fraction", 1), ("min_frequency", 1.1),
    ("repeats", 1), ("repeats", 2.5), ("n_estimators", 0), ("random_state", -1),
    ("target_k", True), ("target_k", 0), ("target_k", 7), ("n_jobs", 0),
])
def test_invalid_settings(name, value):
    args = dict(target_k=2, repeats=2, n_estimators=1)
    args[name] = value
    with pytest.raises(ValueError, match=name):
        stability.estimate_stability(*_data(), **args)


def test_validate_training_data():
    X, y = _data()
    for features, labels in [
        (X, y.iloc[::-1]), (X, y * 0), (X, y.mask(y == 1)),
        (X, y + np.linspace(0, 1, len(y))), (X.assign(a=np.inf), y),
        (X.rename(columns={"b": "a"}), y),
    ]:
        with pytest.raises(ValueError):
            stability.estimate_stability(features, labels, 2, repeats=2, n_estimators=1)
