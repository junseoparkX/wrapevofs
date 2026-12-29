"""Budget-matched evolutionary and uniform searches over single feature swaps."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from numbers import Integral

import numpy as np

from wrapevofs.selectors.nsga2 import _survive


def _uniform_order(total, rng):
    """Lazy Fisher-Yates shuffle using space proportional to the draws."""
    moved = {}
    for last in range(total - 1, -1, -1):
        pos = int(rng.integers(last + 1))
        item = moved.get(pos, pos)
        tail = moved.pop(last, last)
        if pos != last:
            moved[pos] = tail
        yield item


def evolve_swaps(
    removable: tuple[int, ...],
    additions: tuple[int, ...],
    evaluate: Callable[[tuple[int, int]], Sequence[float]],
    *,
    population_size: int = 8,
    generations: int = 4,
    random_state: int = 42,
    uniform: bool = False,
) -> list[dict]:
    """Evaluate distinct (drop, add) pairs with three or four minimized costs.

    Both arms share a uniformly sampled initial generation. The evolutionary
    arm crosses tournament winners and mutates each position independently
    with probability 1/4. The control continues drawing uniform unseen pairs.
    """
    for indices in (removable, additions):
        if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in indices):
            raise ValueError("Feature indices must be nonnegative integers.")
        if len(set(indices)) != len(indices):
            raise ValueError("Feature indices must be unique within each pool.")
    if not set(removable).isdisjoint(additions):
        raise ValueError("Drop and addition pools must be disjoint.")
    params = population_size, generations, random_state
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in params):
        raise ValueError("Population, generations and random seed must be integers.")
    population_size, generations, random_state = map(int, params)
    if population_size < 1 or generations < 1 or random_state < 0 or not isinstance(uniform, bool):
        raise ValueError("Require positive budgets, a nonnegative seed and a boolean uniform flag.")

    n_drop, n_add = len(removable), len(additions)
    total = n_drop * n_add
    draw_seed, evolution_seed = np.random.SeedSequence(random_state).spawn(2)
    rng = np.random.default_rng(evolution_seed)
    scores = {}
    # Exclude any swaps already evaluated by crossover or mutation.
    remaining = (i for i in _uniform_order(total, np.random.default_rng(draw_seed)) if i not in scores)
    parents, priorities, trace = [], [], []

    def tournament():
        if len(parents) == 1:
            return parents[0]
        a, b = rng.choice(len(parents), 2, replace=False)
        return parents[a if priorities[a] <= priorities[b] else b]

    def mutate(position, size):
        if size == 1 or rng.random() >= 0.25:
            return position
        alternative = int(rng.integers(size - 1))
        return alternative + (alternative >= position)

    def propose():
        if parents and not uniform:
            for _ in range(12):
                drop = mutate(tournament() // n_add, n_drop)
                add = mutate(tournament() % n_add, n_add)
                child = drop * n_add + add
                if child not in scores:
                    return child
        return next(remaining)

    dimensions = None
    for generation in range(1, generations + 1):
        children = []
        for _ in range(min(population_size, total - len(scores))):
            child = propose()
            drop, add = divmod(child, n_add)
            pair = int(removable[drop]), int(additions[add])
            costs = np.asarray(evaluate(pair), dtype=float)
            if costs.shape not in ((3,), (4,)) or not np.isfinite(costs).all():
                raise ValueError("evaluate must return three or four finite costs.")
            if dimensions is not None and dimensions != costs.size:
                raise ValueError("evaluate must return the same number of costs for every pair.")
            dimensions = costs.size
            scores[child] = costs.copy()
            children.append(child)
        if children:
            parents, priorities = _survive(parents + children, scores, population_size, rng)
        trace.append(dict(generation=generation, evaluated=len(children),
                          cumulative_evaluations=len(scores),
                          first_front_size=sum(rank == 0 for rank, _ in priorities)))
    return trace
