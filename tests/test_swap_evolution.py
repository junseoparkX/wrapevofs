import json
from itertools import product

import numpy as np
import pytest

from wrapevofs.selectors.swap_evolution import evolve_swaps


def _run(drop=(9, 5, 1, 3, 0), add=tuple(range(10, 30)), **kwargs):
    pairs = []

    def evaluate(pair):
        assert type(pair) is tuple and all(type(i) is int for i in pair)
        d, a = pair
        assert d in drop and a in add
        pairs.append(pair)
        return d, a, d + a

    trace = evolve_swaps(drop, add, evaluate, **kwargs)
    pop = kwargs.get("population_size", 8)
    generations = kwargs.get("generations", 4)
    total = len(drop) * len(add)
    assert len(trace) == generations
    assert len(pairs) == len(set(pairs)) == min(pop * generations, total)
    json.dumps(trace, allow_nan=False)
    for g, row in enumerate(trace, 1):
        assert row["generation"] == g
        assert row["evaluated"] == max(0, min(pop, total - (g - 1) * pop))
        assert row["cumulative_evaluations"] == min(total, pop * g)
        assert int(total > 0) <= row["first_front_size"] <= min(total, pop)
    return pairs, trace


def test_seeded_arms_share_initialization_and_evaluation_budget():
    evolved, history = _run()
    random, baseline = _run(uniform=True)
    assert evolved[:8] == random[:8] and history[0] == baseline[0]
    assert evolved[8:] != random[8:]
    assert (evolved, history) == _run()
    assert (random, baseline) == _run(uniform=True)
    assert random != _run(uniform=True, random_state=17)[0]


def test_uniform_order_is_independent_of_fitness_and_supports_four_costs():
    drop, add = (1, 9, 0), tuple(range(10, 50))
    expected, _ = _run(drop, add, uniform=True)
    seen = []

    def score(pair):
        seen.append(pair)
        return 0.0, 0.0, 0.0, 0.0

    trace = evolve_swaps(drop, add, score, uniform=True)
    assert seen == expected
    assert all(row["first_front_size"] == 8 for row in trace)


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("n,m,pop", [
    (0, 2, 3), (3, 0, 3), (1, 1, 2), (1, 7, 3), (8, 1, 2),
    (4, 4, 5), (3, 2, 1), (1, 6, 1), (2, 2, 8),
])
def test_exact_exhaustion_and_singleton_coordinates(uniform, n, m, pop):
    drop, add = tuple(range(n)), tuple(range(n, n + m))
    pairs, trace = _run(drop, add, population_size=pop, generations=8, uniform=uniform)
    assert set(pairs) == set(product(drop, add))
    assert trace[-1]["evaluated"] == 0


def test_large_product_with_small_budget():
    drop, add = tuple(range(100_000)), tuple(range(100_000, 200_000))
    seen = []

    def score(pair):
        seen.append(pair)
        return (0 if len(seen) == 1 else 1,) * 3

    trace = evolve_swaps(drop, add, score, population_size=4, generations=3)
    assert len(set(seen)) == 12
    assert all(row["first_front_size"] == 1 for row in trace)


@pytest.mark.parametrize("kwargs", [
    dict(population_size=0), dict(generations=0), dict(random_state=-1),
    dict(generations=True), dict(population_size=1.5), dict(uniform="yes"),
    dict(drop=(1, 1)), dict(drop=(-1,)), dict(add=(1, 2)), dict(add=(False,)),
])
def test_invalid_values(kwargs):
    with pytest.raises(ValueError):
        _run(**kwargs)


@pytest.mark.parametrize("costs", [(1, 2), (1, 2, np.inf), (1, 2, np.nan, 0), [[1, 2, 3]]])
def test_reject_invalid_objectives(costs):
    with pytest.raises(ValueError, match="finite costs"):
        evolve_swaps((1,), (2,), lambda _: costs)


def test_reject_changed_objective_count():
    scores = iter([(1, 2, 3), (1, 2, 3, 4)])
    with pytest.raises(ValueError, match="same number"):
        evolve_swaps((1,), (2, 3), lambda _: next(scores))
