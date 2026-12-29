"""NSGA-II over variable-length feature subsets, with all objectives minimized."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations
from numbers import Integral

import numpy as np


Mask = tuple[int, ...]


def _matrix(costs: np.ndarray) -> np.ndarray:
    matrix = np.asarray(costs, dtype=float)
    if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("costs must be a finite 2-D array with at least one objective")
    return matrix


def nondominated_fronts(costs: np.ndarray) -> list[list[int]]:
    """Return row indices by Pareto rank, retaining ties in the same front."""
    matrix = _matrix(costs)
    n = len(matrix)
    dominates = np.ones((n, n), dtype=bool)
    better = np.zeros_like(dominates)
    for column in matrix.T:
        dominates &= column[:, None] <= column
        better |= column[:, None] < column
    dominates &= better
    counts = dominates.sum(axis=0)
    fronts = []
    while (front := np.flatnonzero(counts == 0)).size:
        fronts.append(front.tolist())
        counts[front] = -1
        counts -= dominates[front].sum(axis=0)
    return fronts


def crowding_distance(costs: np.ndarray) -> np.ndarray:
    """Compute normalized NSGA-II neighbor distances within one front."""
    matrix = _matrix(costs)
    if len(matrix) <= 2:
        return np.full(len(matrix), np.inf)
    distance = np.zeros(len(matrix))
    for column in matrix.T:
        order = np.argsort(column, kind="stable")
        values = column[order]
        if values[-1] == values[0]:
            continue
        distance[order[[0, -1]]] = np.inf
        distance[order[1:-1]] += (values[2:] - values[:-2]) / (values[-1] - values[0])
    return distance


def _survive(pool, scores, capacity, rng):
    """Keep full fronts, truncating the final one by descending crowding."""
    costs = np.array([scores[mask] for mask in pool])
    parents = []
    priorities = []
    for rank, front in enumerate(nondominated_fronts(costs)):
        distance = crowding_distance(costs[front])
        # Randomize only ties, including duplicate objective vectors.
        order = sorted(rng.permutation(len(front)), key=lambda j: -distance[j])
        for j in order[:capacity - len(parents)]:
            parents.append(pool[front[j]])
            priorities.append((rank, -distance[j]))
        if len(parents) == capacity:
            break
    return parents, priorities


def _initial_sizes(low, high, capacity, seed_band):
    """Seed compact panels, then spread remaining slots over the allowed range."""
    start, stop = seed_band
    feasible = range(max(start, low), min(stop, high) + 1)
    indices = np.linspace(0, len(feasible) - 1, min(capacity, len(feasible)), dtype=int)
    prefixes = [feasible[i] for i in indices]
    others = [s for s in range(low, high + 1) if s not in feasible]
    count = min(len(others), capacity - len(prefixes))
    indices = np.linspace(0, len(others) - 1, count, dtype=int)
    return prefixes, [others[i] for i in indices]


def evolve(
    p: int,
    evaluate: Callable[[Mask], Sequence[float]],
    *,
    min_size: int,
    max_size: int,
    population_size: int,
    generations: int,
    random_state: int,
    weights: np.ndarray,
    seed_band: tuple[int, int] = (5, 8),
) -> list[dict]:
    """Evaluate each distinct mask once and return a JSON-compatible trace.

    Generation one is the initial population. The callback receives a sorted
    tuple of column positions and returns four finite costs to minimize. It can
    retain the complete archive independently of the surviving population.
    The inclusive seed_band supplies ranked prefixes for initialization only.
    """
    if not isinstance(seed_band, (tuple, list)) or len(seed_band) != 2:
        raise ValueError("seed_band must contain two integer sizes")
    params = (p, min_size, max_size, population_size, generations, random_state)
    if any(isinstance(x, bool) or not isinstance(x, Integral) for x in (*params, *seed_band)):
        raise ValueError("dimensions, population, generations and seed must be integers")
    if not 1 <= seed_band[0] <= seed_band[1]:
        raise ValueError("seed_band must be an ordered pair of positive sizes")
    if not 1 <= min_size <= max_size <= p:
        raise ValueError("require 1 <= min_size <= max_size <= p")
    if population_size < 2 or generations < 1 or random_state < 0:
        raise ValueError("require population_size >= 2, generations >= 1 and random_state >= 0")
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (p,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("weights must contain p finite nonnegative values")
    rng = np.random.default_rng(random_state)
    ranked = np.argsort(-weights, kind="stable")
    # Even zero-preference positions remain reachable when a large mask is needed.
    if weights.max() > 0:
        weights = np.maximum(weights / weights.max(), 1e-12)
    else:
        weights = np.ones(p)
    scores: dict[Mask, np.ndarray] = {}
    parents: list[Mask] = []
    priorities = []
    trace = []

    def add(mask, count):
        available = np.flatnonzero(~mask)
        prob = weights[available]
        indices = rng.choice(available, count, replace=False, p=prob / prob.sum())
        mask[indices] = True

    def remove(mask, count):
        mask[rng.choice(np.flatnonzero(mask), count, replace=False)] = False

    def sample(size):
        mask = np.zeros(p, dtype=bool)
        add(mask, size)
        return tuple(np.flatnonzero(mask).tolist())

    def tournament():
        a, b = rng.choice(len(parents), 2, replace=False)
        return parents[a if priorities[a] <= priorities[b] else b]

    def offspring():
        left = np.zeros(p, dtype=bool)
        right = np.zeros(p, dtype=bool)
        left[list(tournament())] = True
        right[list(tournament())] = True
        mask = np.where(rng.random(p) < 0.5, left, right)
        size = mask.sum()
        if size < min_size:
            add(mask, min_size - size)
        elif size > max_size:
            remove(mask, size - max_size)
        # Independent moves allow variable size as well as fixed-size swaps.
        if rng.random() < 0.25 and mask.sum() < max_size:
            add(mask, 1)
        if rng.random() < 0.25 and mask.sum() > min_size:
            remove(mask, 1)
        if rng.random() < 0.5 and mask.sum() < p:
            drop = rng.choice(np.flatnonzero(mask))
            add(mask, 1)
            mask[drop] = False
        return tuple(np.flatnonzero(mask).tolist())

    prefixes, sizes = _initial_sizes(min_size, max_size, population_size, seed_band)
    seeds = [tuple(sorted(ranked[:s].tolist())) for s in prefixes]
    seeds.extend(sample(s) for s in sizes)
    # A lazy fallback guarantees termination, even for a single feasible subset.
    remaining = (
        mask for size in range(min_size, max_size + 1)
        for mask in combinations(range(p), size) if mask not in scores
    )
    exhausted = False
    for generation in range(1, generations + 1):
        children = []
        while not exhausted and len(children) < population_size:
            if generation == 1 and len(children) < len(seeds):
                candidate = seeds[len(children)]
            else:
                for attempt in range(12):
                    if generation > 1 and attempt < 8:
                        candidate = offspring()
                    else:
                        candidate = sample(rng.integers(min_size, max_size + 1))
                    if candidate not in scores:
                        break
                else:
                    candidate = next(remaining, None)
                    if candidate is None:
                        exhausted = True
                        break
            costs = np.asarray(evaluate(candidate), dtype=float)
            if costs.shape != (4,) or not np.isfinite(costs).all():
                raise ValueError("evaluate must return four finite costs")
            scores[candidate] = costs.copy()
            children.append(candidate)
        if children:
            parents, priorities = _survive(parents + children, scores, population_size, rng)
        trace.append({
            "generation": generation,
            "evaluated": len(children),
            "cumulative_evaluations": len(scores),
            "population_size": len(parents),
            "first_front_size": sum(rank == 0 for rank, _ in priorities),
            "min_size": min(map(len, parents)),
            "max_size": max(map(len, parents)),
        })
    return trace
