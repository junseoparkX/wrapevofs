import json

import numpy as np
import pandas as pd
import pytest

from wrapevofs import (AdaptiveConfig, GroupConfig, run_adaptive_search,
                       run_group_search, run_consensus_search, ConsensusConfig)


def data(classes=2):
    r = np.random.default_rng(79)
    X = pd.DataFrame(r.normal(size=(60, 12)), columns=list("abcdefghijkl"))
    X["duplicate"] = -X["a"]
    y = pd.Series(np.arange(len(X)) % classes)
    return X, y


SMALL = dict(refit_repeats=3, refit_trees=3, n_estimators=4, cv_folds=2)


@pytest.mark.parametrize("mode,options", [
    ("retain", dict(retain_at=0, expand_below=0, score_floor=0)),
    ("expand", dict(expand_below=1, retain_at=1)),
    ("exchange", dict(expand_below=0, retain_at=1)),
    ("diversify", dict(diversify_at=0))
])
def test_modes(mode, options, tmp_path):
    X, y = data(3 if mode=="expand" else 2)
    cfg = AdaptiveConfig(**SMALL, locking_trees=5, generations=2, **options)
    result = run_adaptive_search(X, y, config=cfg)
    result.save(tmp_path)
    obj = json.loads((tmp_path / "adaptive.json").read_text())
    assert obj == result.to_dict()
    assert obj["mode"] == mode and len(result.bank) == 5
    assert len(obj["grouping"]["groups"]) == 12
    assert obj["selected_features"] == result.bank[result.locks["regret_constrained_medoid"]]["features"]
    best = max(c["score"] for c in result.bank)
    assert result.bank[result.locks["regret_constrained_medoid"]]["score"] >= best - .01 - 1e-12
    hashes = {c.mask_hash for c in result.archive}
    assert len(hashes) == len(result.archive)
    assert set(obj["frontier"]) <= hashes
    for run, trace in zip(result.bank, result.traces):
        fs = set(run["features"])
        assert 5 <= len(fs) <= 8 and "duplicate" not in fs
        assert set(trace["visited"]) <= hashes
        assert trace["selected"] in trace["visited"]
        assert np.isclose(run["score"], np.mean(run["folds"]))
        if mode == "retain":
            assert run["features"] == obj["seed"]["features"] and not trace["history"]
        if mode == "exchange":
            assert set(obj["metadata"]["core_features"]) <= fs
            assert len(fs.symmetric_difference(obj["seed"]["features"])) <= 2
    if mode == "expand":
        assert run_adaptive_search(X, y, config=cfg).to_dict() == obj


def test_identity_and_collapsed_band():
    X, y = data()
    X = X.drop(columns="duplicate")
    expected = run_consensus_search(X, y, config=ConsensusConfig(**SMALL, population_size=4, generations=1))
    actual = run_group_search(X, y, config=GroupConfig(**SMALL))
    assert actual.seed == expected.choices["band"]
    single = pd.DataFrame({"x": X.a, "a": X.a})
    selected = run_adaptive_search(single, y, config=AdaptiveConfig(**SMALL, locking_trees=4))
    assert selected.selected_features == ("a",)
    assert selected.grouped.metadata["effective_band"] == [1, 1]


@pytest.mark.parametrize("kwargs", [
    dict(expand_below=.7, retain_at=.6), dict(score_floor=np.nan), dict(threshold=0),
    dict(population_size=1), dict(generations=0), dict(band_max=4), dict(locking_seed=-1),
])
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        AdaptiveConfig(**kwargs)


def test_row_integrity():
    X, y = data()
    with pytest.raises(ValueError, match="index"):
        run_adaptive_search(X, y.iloc[::-1])
