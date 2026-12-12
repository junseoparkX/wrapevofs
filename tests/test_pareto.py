"""Independent contracts for the experimental WrapEvoFS v2.2 search."""
import json
from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from wrapevofs import ParetoCandidate, ParetoConfig, run_pareto_search
from wrapevofs.pareto import _choices, _frontier

FAST = ParetoConfig(n_estimators=3, stability_repeats=3, stability_trees=4,
                    population_size=8, generations=2)


@pytest.fixture
def data():
    rng = np.random.default_rng(169)
    frame = pd.DataFrame(rng.normal(size=(30, 10)), columns=list("abcdefghij"))
    frame["b"] = -frame["a"]
    frame["c"] = np.round(frame["c"])
    labels = pd.Series(["low", "high"] * 15)
    return frame, labels


def test_reference_cannot_change_search_or_any_unguarded_choice(data):
    x, y = data
    base = run_pareto_search(x, y, config=FAST)
    assert base.reference is base.choices["guarded"] is None
    assert len(base.archive) == 16
    for ref in [list("a"), list("jihgfedcba")]:
        result = run_pareto_search(x, y, config=FAST, reference_features=ref)
        assert result.reference.features == tuple(sorted(ref))
        assert base.archive == result.archive
        assert base.history == result.history
        assert base.frontier == result.frontier
        assert base.band_frontier == result.band_frontier
        for name, c in base.choices.items():
            if name != "guarded":
                assert c == result.choices[name]
        if len(ref) == 1:
            assert result.metadata["fallback"]
            assert result.choices["guarded"] is result.reference


def test_all_objectives_and_full_archive(data):
    x, y = data
    result = run_pareto_search(x, y, config=FAST)
    assert len({c.mask_hash for c in result.archive}) == len(result.archive)
    assert result.metadata["importance_top_n"] == 2
    votes = dict(zip(x.columns, result.metadata["positive_frequencies"]))
    for c in result.archive:
        assert c.size == len(set(c.features))
        assert 0 <= c.score <= 1 and c.score == np.mean(c.fold_scores)
        assert c.stability == pytest.approx(np.mean([votes[f] for f in c.features]))
        corr = x[list(c.features)].corr(method="spearman")
        expect = [abs(corr.loc[i, j]) for i, j in combinations(c.features, 2)]
        assert c.redundancy == pytest.approx(np.mean(expect) if expect else 0)
    for front, bank in [(result.frontier, result.archive),
                        (result.band_frontier, [c for c in result.archive if 5 <= c.size <= 8])]:
        for c in bank:
            dominated = any(all(v <= w for v, w in zip(a.costs, c.costs)) and a.costs != c.costs
                            for a in bank)
            assert (c in front) == (not dominated)
    assert result.choices["predictive"].score == max(c.score for c in result.archive)
    assert 5 <= result.choices["band"].size <= 8
    for name in ("stable", "compact", "diverse"):
        c = result.choices[name]
        assert c in result.frontier
        assert c.score >= result.choices["predictive"].score - FAST.regret_tolerance


def mock_candidate(size, score, stability, redundancy, name):
    return ParetoCandidate(tuple(str(i) for i in range(size)), score,
                           (score,) * 3, stability, redundancy, name)


def test_guard_is_reference_relative_and_boundary_inclusive():
    ref = mock_candidate(15, 0.83, 0.8, 0.1, "r")
    exact = mock_candidate(6, ref.score - 0.01, 0.8, 0.2, "e")
    best = mock_candidate(8, 0.90, 0.7, 0.3, "b")
    low = mock_candidate(5, ref.score - 0.01001, 0.9, 0.0, "l")
    front = _frontier([best, exact, low])
    selections = _choices(front, front, ref, .01)
    assert selections["band"] == best
    assert selections["guarded"] == exact
    assert _choices(front, front, replace(ref, stability=.81), .01)["guarded"].mask_hash == "r"
    assert _choices(front, front, replace(ref, features=exact.features), .01)["guarded"].mask_hash == "r"


def test_band_frontier_is_conditioned_on_size():
    too_small = mock_candidate(1, .95, 1, 0, "a")
    small = mock_candidate(5, .88, .75, .25, "b")
    assert _frontier([too_small, small]) == (too_small,)
    assert _choices([too_small], [small], None, .01)["band"] == small


def test_exhaustion_multiclass_and_constants(data, tmp_path):
    x, _ = data
    x = x[["a", "b"]].copy()
    x["b"] = 0
    y = pd.Series(["red", "green", "blue"] * 10)
    r = run_pareto_search(x, y, config=FAST, reference_features=["a", "b"])
    assert len(r.archive) == 3
    assert r.reference.redundancy == 1 and r.metadata["positive_frequencies"][1] == 0
    assert r.choices["band"] is None and r.metadata["fallback"]
    assert r.choices["guarded"] == r.reference
    r.save(tmp_path)
    assert json.loads((tmp_path / "pareto.json").read_text(encoding="utf-8")) == r.to_dict()
    df = pd.read_csv(tmp_path / "candidates.csv")
    assert len(df) == 4 and df.reference.sum() == 1
    assert all('"green"' not in path.read_text(encoding="utf-8") for path in tmp_path.iterdir())


@pytest.mark.parametrize("kwargs", [
    {"min_size": 0}, {"max_size": 2, "min_size": 3}, {"population_size": True},
    {"generations": 0}, {"cv_folds": 1}, {"sample_fraction": 1}, {"importance_fraction": 0},
    {"band_min": 9}, {"stability_repeats": 1}, {"n_jobs": 0},
    {"random_state": -1}, {"regret_tolerance": np.nan}, {"n_estimators": 0.5},
])
def test_bad_config(kwargs):
    with pytest.raises(ValueError):
        ParetoConfig(**kwargs)


@pytest.mark.parametrize("ref", [[], ["a", "a"], ["absent"], "ab"])
def test_bad_reference(data, ref):
    with pytest.raises(ValueError, match="reference_features"):
        run_pareto_search(*data, config=FAST, reference_features=ref)


def test_bad_development_data(data):
    x, y = data
    for xx, yy in [(x, y.iloc[::-1]), (x, y.where(y.index == 0, "low")),
                   (x.rename(columns={"a":"b"}), y), (x.assign(a=np.inf), y),
                   (x, pd.Series(np.arange(len(y)) / 7))]:
        with pytest.raises(ValueError):
            run_pareto_search(xx, yy, config=FAST)
