import json
from itertools import combinations

import numpy as np
import pytest

from wrapevofs.selectors.nsga2 import crowding_distance, evolve, nondominated_fronts


def test_fronts_minimize_all_objectives_and_retain_equal_rows():
    costs = np.array([
        [0, 3, 1, 2],
        [1, 2, 1, 2],
        [1, 2, 1, 2],
        [2, 2, 1, 2],
        [2, 3, 1, 2],
        [2, 3, 0, 2],
        [2, 3, 1, 1],
    ])
    assert nondominated_fronts(costs) == [[0, 1, 2, 5, 6], [3], [4]]
    assert nondominated_fronts(np.empty((0, 4))) == []


def test_crowding_normalizes_spans_and_ignores_constant_objectives():
    costs = np.array([[0, 50, 4], [2, 30, 4], [3, 10, 4], [5, 0, 4]])
    np.testing.assert_allclose(crowding_distance(costs), [np.inf, 1.4, 1.2, np.inf])
    np.testing.assert_array_equal(crowding_distance(np.ones((4, 4))), np.zeros(4))
    for n in (0, 1, 2):
        np.testing.assert_array_equal(crowding_distance(costs[:n]), np.full(n, np.inf))


@pytest.mark.parametrize("bad", [[1, 2], [[np.inf]], [[np.nan]], [[], []]])
def test_invalid_cost_matrices(bad):
    with pytest.raises(ValueError, match="costs"):
        nondominated_fronts(bad)
    with pytest.raises(ValueError, match="costs"):
        crowding_distance(bad)


def _run(p=12, **overrides):
    args = dict(min_size=1, max_size=p, population_size=14, generations=4,
                random_state=7, weights=np.arange(p))
    args.update(overrides)
    evaluated = []

    def evaluate(mask):
        assert isinstance(mask, tuple) and mask == tuple(sorted(set(mask)))
        assert all(type(i) is int and 0 <= i < p for i in mask)
        assert args["min_size"] <= len(mask) <= args["max_size"]
        evaluated.append(mask)
        return -sum(mask), len(mask), mask[0], mask[-1]

    trace = evolve(p, evaluate, **args)
    assert len(evaluated) == len(set(evaluated))
    assert len(trace) == args["generations"]
    assert sum(row["evaluated"] for row in trace) == len(evaluated)
    assert trace[-1]["cumulative_evaluations"] == len(evaluated)
    json.dumps(trace, allow_nan=False)
    return evaluated, trace


def test_seeded_search_spans_sizes_repeats_and_respects_budget():
    masks, trace = _run()
    assert (masks, trace) == _run()
    assert masks != _run(random_state=8)[0]
    assert len(masks) == 14 * 4
    assert {len(m) for m in masks[:14]} == set(range(1, 13))
    for size in range(5, 9):
        assert tuple(range(12 - size, 12)) in masks[:14]
    for generation, row in enumerate(trace, start=1):
        assert row["generation"] == generation
        assert row["evaluated"] == row["population_size"] == 14
        assert 1 <= row["first_front_size"] <= 14
        assert row["cumulative_evaluations"] == generation * 14


def test_elitism_keeps_dominating_parent_across_generations():
    # The five-feature prefix wins on every objective.
    champion = (0, 1, 2, 3, 4)
    trace = evolve(20, lambda m: [0 if m == champion else 1] * 4,
                   min_size=5, max_size=12, population_size=10,
                   generations=5, random_state=33, weights=np.arange(20, 0, -1))
    assert all(row["min_size"] == 5 and row["first_front_size"] == 1 for row in trace)


def test_custom_seed_band_only_controls_prefixes_and_respects_size_bounds():
    masks, _ = _run(min_size=3, max_size=10, seed_band=(1, 4))
    assert masks[:2] == [(9, 10, 11), (8, 9, 10, 11)]
    assert {len(m) for m in masks[:14]} == set(range(3, 11))
    masks, _ = _run(population_size=2, seed_band=(2, 10))
    assert [len(m) for m in masks[:2]] == [2, 10]


@pytest.mark.parametrize("p,low,high", [(1, 1, 1), (4, 2, 2), (4, 1, 4), (5, 4, 5)])
def test_finite_space_exhaustion(p, low, high):
    masks, trace = _run(p, min_size=low, max_size=high, population_size=5,
                        generations=5, weights=np.zeros(p))
    expected = {m for s in range(low, high + 1) for m in combinations(range(p), s)}
    assert set(masks) == expected
    assert trace[-1]["evaluated"] == 0
    assert trace[-1]["population_size"] == min(5, len(expected))


@pytest.mark.parametrize("args", [
    dict(min_size=0), dict(min_size=4, max_size=3), dict(max_size=13),
    dict(generations=0), dict(population_size=1), dict(random_state=-1),
    dict(min_size=True), dict(generations=2.5), dict(weights=np.ones(11)),
    dict(weights=-np.ones(12)), dict(weights=np.full(12, np.nan)),
    dict(seed_band=(5, 2)), dict(seed_band=(5,)), dict(seed_band=(0, 9)),
])
def test_invalid_parameters(args):
    with pytest.raises(ValueError):
        _run(**args)


@pytest.mark.parametrize("costs", [[1, 2, 3], [0, 0, 0, np.nan], [[1, 2, 3, 4]]])
def test_callback_requires_four_finite_costs(costs):
    with pytest.raises(ValueError, match="four finite"):
        evolve(3, lambda _: costs, min_size=1, max_size=3, population_size=2,
               generations=1, random_state=0, weights=np.ones(3))
