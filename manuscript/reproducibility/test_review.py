"""Additional tests for the portable reviewer programs."""
from math import isinf
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulation import draw, screen, recovery
from sensitivity import distance, sensitivity, BEST, FULL, LIMIT, UNIQUE
from review import verify, summary


def test_artificial_splits():
    x, y, truth = draw("additive", 10)
    z, _, test_truth = draw("additive", 10, test=True)
    assert x.shape == (240, 1000) and z.shape == (600, 1000)
    assert truth == test_truth and list(z) == list(x)
    assert not np.array_equal(x.to_numpy(), z.iloc[:240].to_numpy())
    w, b, gs = draw("correlated", 10)
    np.testing.assert_array_equal(y, b)
    assert len(gs["groups"]) == 10 and all(len(g) == 4 for g in gs["groups"])
    assert ((x != w).any(axis=0)).sum() == 30
    assert len(screen(x, y).columns) == 60
    no_pairs = recovery(truth["signals"], truth)
    assert np.isnan(no_pairs["pair_hits"]) and np.isnan(no_pairs["group_pair_hits"])


def test_frozen_study():
    assert len(verify()) == 60
    summary()


def test_coincident_masks():
    a, b = map(frozenset, ("ab", "ac"))
    selected, radii = sensitivity([a, a, b, b, b], {a:.8, b:.794})
    assert selected[LIMIT] == b and selected[UNIQUE] == a
    assert radii[BEST] == pytest.approx(.003)
    assert radii[LIMIT] == pytest.approx(.002)
    assert isinf(radii[FULL])


def test_boundary():
    assert distance([.01, 0.], 1) == 0.
    assert distance([.01, 0.], 2) == 0.
    assert distance([0., 0.], 1) == pytest.approx(.01)
    assert distance([1., 1.], 1) == pytest.approx(.01)


@pytest.mark.parametrize("n", range(1, 6))
def test_distance_against_linear_program(n):
    rng = np.random.default_rng(n)
    for scores in (rng.uniform(size=n), np.zeros(n), np.ones(n), rng.uniform(.49,.51,n)):
        for p in range(n+1):
            identity = np.eye(n+1)
            obj = identity[-1]
            a, b = [], []
            for j, value in enumerate(scores):
                for sign in (1,-1):
                    a.append(sign*identity[j]-obj)
                    b.append(sign*value)
                if j:
                    a.append(identity[j]-identity[j-1])
                    b.append(0.)
                    if p:
                        sign = 1 if j < p else -1
                        a.append(sign*(identity[0]-identity[j]))
                        b.append(.01*sign)
            result = linprog(obj, A_ub=a, b_ub=b, bounds=(0,1), method="highs")
            assert result.success and abs(distance(scores,p)-result.fun) < 1e-10
