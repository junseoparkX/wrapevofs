"""Equal rational Jaccard means must reach the documented score tie-break."""

from fractions import Fraction
from itertools import permutations
from math import isnan

import pytest

from wrapevofs import LockingCandidate, LockingConfig, lock_representative_run

UNIVERSE = tuple(f"x{i:02d}" for i in range(12))
CONFIG = LockingConfig(
    enabled=True, strategy="regret_constrained_medoid", regret_tolerance=0.01
)


def _candidate(run, mask, score):
    features = tuple(UNIVERSE[k] for k in sorted(mask))
    return LockingCandidate(run, features, score, candidate_universe=UNIVERSE)


@pytest.mark.parametrize(
    "masks,scores,expected_means,winner",
    [
        pytest.param(
            [(set(range(8)) - {drop}) | {add}
             for drop, add in [(4, 8), (4, 9), (5, 10), (6, 10), (7, 11)]],
            [.800, .801, .802, .804, .803],
            [Fraction(29, 45)] * 4 + [Fraction(3, 5)],
            3,
            id="five-single-exchanges",
        ),
        pytest.param(
            [set(range(4)) | set(pair)
             for pair in [(5, 9), (4, 9), (5, 11), (5, 10), (4, 11)]],
            [.805, .804, .803, .802, .801],
            [Fraction(n, d) for n, d in [(37, 56), (17, 28), (37, 56), (17, 28), (17, 28)]],
            0,
            id="two-tied-medoids",
        ),
    ],
)
def test_exact_ties_reach_the_score_rule_in_all_input_orders(
    masks, scores, expected_means, winner
):
    candidates = [_candidate(i, m, scores[i]) for i, m in enumerate(masks)]
    for order in permutations(candidates):
        result = lock_representative_run(list(order), CONFIG)
        assert result.selected_run_id == winner
        assert result.selected_features == list(candidates[winner].features)
        audit = result.candidate_audit.set_index("run_id")
        for i, expected in enumerate(expected_means):
            assert audit.at[i, "mean_jaccard"] == float(expected)


@pytest.mark.parametrize(
    "scores,eligible,winner",
    [
        ([.800, .800, .800, .801, .801], [0, 1, 2, 3, 4], 0),
        ([.75, .75, .75, .801, .801], [3, 4], 3),
        ([.75, .75, .75, .75, .801], [4], 4),
    ],
)
def test_exclude_ineligible_masks_before_counting_duplicate_votes(scores, eligible, winner):
    masks = [{0, 1}] * 3 + [{0, 2}] * 2
    if len(eligible) == 1:
        masks[3] = masks[0]
    candidates = [_candidate(i, m, scores[i]) for i, m in enumerate(masks)]
    result = lock_representative_run(candidates[::-1], CONFIG)
    assert result.selected_run_id == winner
    assert result.metadata["eligible_run_ids"] == eligible
    audit = result.candidate_audit.set_index("run_id")
    if len(eligible) == 1:
        assert isnan(audit.at[winner, "mean_jaccard"])
    elif len(eligible) == 2:
        assert audit.at[winner, "mean_jaccard"] == 1.0
    else:
        assert audit.at[winner, "mean_jaccard"] == float(Fraction(2, 3))
