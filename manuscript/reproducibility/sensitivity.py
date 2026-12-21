"""Audit training locks and score sensitivity on artificial banks only."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from math import inf
import numpy as np
from simulation import require
from wrapevofs import LockingCandidate, LockingConfig, lock_representative_run

BEST = "highest_locking_score"
TOP3 = "legacy_top3_medoid"
FULL = "unrestricted_medoid"
LIMIT = "regret_constrained_medoid"
UNIQUE = "one_vote_per_mask"
RULES = {BEST: 1, TOP3: 3, FULL: 5, LIMIT: None}
DELTA = .01


def overlap(x, y):
    return Fraction(len(x & y), len(x | y))


def medoid(pool):
    """Input is sorted by decreasing score. Include self once, a common constant."""
    return max(dict.fromkeys(pool), key=lambda m: sum(overlap(m, b) for b in pool))


def choices(order, counts, prefix):
    expanded = tuple(m for m in order for _ in range(counts[m]))
    eligible = expanded[:sum(counts[m] for m in order[:prefix])]
    return {BEST:order[0], TOP3:medoid(expanded[:3]), FULL:medoid(expanded),
            LIMIT:medoid(eligible), UNIQUE:medoid(order[:prefix])}


@lru_cache(None)
def paths(n, prefix, delta):
    """Ordered scores. Index 0 is best. Prefix 0 means rank constraints only."""
    require(0 < delta < 1 and 0 <= prefix <= n, "invalid tolerance or prefix")
    d = np.full((n, n), inf)
    np.fill_diagonal(d, 0.)
    for i in range(1, n):
        d[i-1, i] = 0
        if prefix:
            if i < prefix:
                d[i, 0] = delta
            else:
                d[0, i] = -delta
    for j in range(n):
        d = np.minimum(d, np.add.outer(d[:, j], d[j]))
    return d


def distance(values, p, delta=DELTA):
    """Distance in the maximum norm to the closure of one feasible score cell."""
    s = np.asarray(values, dtype=float)
    D = paths(len(s), p, delta)
    lower = s.reshape(1, -1)
    upper = s.reshape(-1, 1)
    return max(0., float(((lower-upper-D)/2).max()),
               float((-upper-D).max()), float((lower-1-D).max()))


def sensitivity(masks, scores):
    """Distinct masks have strict ranks and repeated copies share a score."""
    counts = Counter(masks)
    order = tuple(sorted(counts, key=scores.get, reverse=True))
    require(len(set(scores.values())) == len(order), "distinct masks tied on score")
    gaps = [scores[order[0]] - scores[m] for m in order]
    chosen = choices(order, counts, sum(g <= DELTA for g in gaps))
    radii = dict.fromkeys(chosen, inf)
    for candidate_order in permutations(order):
        values = [scores[m] for m in candidate_order]
        rank_only = distance(values, 0)
        for prefix in range(1, len(order)+1):
            cost = distance(values, prefix)
            for rule, mask in choices(candidate_order, counts, prefix).items():
                if mask != chosen[rule]:
                    radius = cost if rule in (LIMIT, UNIQUE) else rank_only
                    radii[rule] = min(radii[rule], radius)
    return chosen, radii


def verify_bank(row):
    candidates, scores, masks = [], {}, []
    for i, c in enumerate(row["bank"]):
        mask = frozenset(c["features"])
        score = c["score"]
        require(c["run_id"] == i and len(c["folds"]) == 3 and np.mean(c["folds"]) == score,
                "development score drift")
        require(scores.setdefault(mask, score) == score, "duplicate score drift")
        masks.append(mask)
        candidates.append(LockingCandidate(i, c["features"], score, c["folds"],
                                            candidate_universe=row["screen"]))
    require(len(candidates) == 5, "bank size")
    for rule, k in RULES.items():
        cfg = LockingConfig(enabled=True, strategy="top_k_jaccard_medoid" if k else rule,
                            top_k=k or 3, regret_tolerance=DELTA, cv_folds=3, random_state=342,
                            locking_metric="macro_ovr_auroc")
        actual = lock_representative_run(candidates, cfg)
        require(actual.selected_run_id == row["locks"][rule], "package lock drift")
    require(masks[row["locks"][LIMIT]] == set(row["chosen"]["adaptive"]), "selected mask drift")
    return masks, scores


def records(row):
    masks, scores = verify_bank(row)
    current, radius = sensitivity(masks, scores)
    for rule, m in current.items():
        yield dict(scenario=row["scenario"], replicate=row["replicate"], distinct=len(scores),
                   rule=rule, mask=masks.index(m), radius=radius[rule],
                   gap=max(scores.values())-scores[m],
                   same_as_package=None if rule == UNIQUE else masks[row["locks"][rule]] == m)


def thresholds(row):
    masks, scores = verify_bank(row)
    counts = Counter(masks)
    order = tuple(sorted(counts, key=scores.get, reverse=True))
    gaps = [scores[order[0]]-scores[m] for m in order]
    require(len(set(gaps)) == len(gaps), "ambiguous order")
    for p, low in enumerate(gaps, 1):
        result = choices(order, counts, p)
        yield dict(scenario=row["scenario"], replicate=row["replicate"],
                   start=low, stop=gaps[p] if p < len(gaps) else inf,
                   distinct=p, votes=sum(counts[m] for m in order[:p]),
                   constrained=masks.index(result[LIMIT]), deduplicated=masks.index(result[UNIQUE]))
