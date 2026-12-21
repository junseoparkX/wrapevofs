"""Conditional uniform search on a frozen, training-only adaptive trace."""
from __future__ import annotations

import hashlib
from itertools import combinations

from train_adaptive import LOCK, check
import numpy as np
from wrapevofs.adaptive import AdaptiveConfig, _evaluator, _lock, _mode
from wrapevofs.group_search import GroupSearchResult
from wrapevofs.locking import LockingCandidate, lock_representative_run
from wrapevofs.pareto import ParetoCandidate, _choices, _frontier
from wrapevofs.selectors.grouping import CorrelationGroups, correlation_groups


def decode(row):
    return ParetoCandidate(tuple(row["features"]), row["score"], tuple(row["fold_scores"]),
                           row["stability"], row["redundancy"], row["mask_hash"])


def pick(seen, mode, tolerance):
    front = _frontier(tuple(seen))
    if mode == "diversify":
        floor = max(c.score for c in front) - tolerance
        return min((c for c in front if c.score >= floor),
                   key=lambda c: (c.redundancy, -c.stability, -c.score, c.mask_hash))
    return _choices(front, front, None, tolerance)["band"]


def proposals(frozen, group, corr, replicate):
    """Map each adaptive mask once, retaining all shared initial masks first."""
    names = group.grouping.representatives
    pos = {s: i for i, s in enumerate(names)}

    def cols(features):
        return tuple(sorted(pos[s] for s in features))

    cfg, seed = group.config, group.seed
    origin = set(cols(seed.features))
    core = cols(group.metadata["core_features"])
    mode = frozen["mode"]
    old = {c.mask_hash: c for c in map(decode, frozen["archive"])}
    check(len(frozen["traces"]) == 5 and len(old) == len(frozen["archive"]), "Archive inventory")
    for c in old.values():
        mask = np.zeros(len(names), dtype=np.uint8)
        mask[list(cols(c.features))] = 1
        check(hashlib.sha256(mask.tobytes()).hexdigest() == c.mask_hash and
              abs(np.mean(c.fold_scores) - c.score) < 1e-12, "Invalid adaptive mask or scores")

    fixed = {c.mask_hash for c in group.seeds}
    for i, trace in enumerate(frozen["traces"]):
        visits = trace["visited"]
        check(visits[0] == seed.mask_hash and len(set(visits)) == len(visits), "Visit order")
        winner = pick([old[h] for h in visits], mode, cfg.regret_tolerance)
        check(trace["run_id"] == i and trace["selected"] == winner.mask_hash, "Adaptive winner")
        n = trace["history"][0]["evaluated"] if trace["history"] else 0
        if mode == "expand":
            # The common seed can also be one of the initial prefixes.
            weights = group.metadata["selection_counts"]
            kept = cols(group.metadata["core_features"][:len(core) // 2])
            free = tuple(j for j in range(len(names)) if j not in kept)
            ranked = sorted(free, key=lambda j: -weights[j])
            lo, hi = group.metadata["effective_band"]
            check(n == hi - lo + 1, "Expansion sizes")
            lookup = {cols(c.features): h for h, c in old.items()}
            starts = [lookup[tuple(sorted(kept + tuple(ranked[:k - len(kept)])))] for k in range(lo, hi + 1)]
            expected = list(dict.fromkeys([seed.mask_hash, *starts]))
            check(visits[:len(expected)] == expected, "Initial expansion masks")
            fixed.update(expected)
        else:
            fixed.update(visits[1:n + 1])

    mapping = {h: cols(old[h].features) for h in sorted(fixed)}
    banned = set(mapping.values())
    rng = np.random.default_rng(np.random.SeedSequence([20261211, cfg.random_state, replicate]))
    if mode in ("exchange", "diversify"):
        drops = tuple(sorted(origin - set(core)))
        if mode == "diversify" and len(origin) > 1:
            drops = max(combinations(sorted(origin), 2), key=lambda pair: corr[pair])
        choices = [tuple(sorted((origin - {d}) | {a})) for d in drops
                   for a in range(len(names)) if a not in origin]
        space = set(choices)
        seed_hashes = {s.mask_hash for s in group.seeds}
        check(all(cols(c.features) in space for h, c in old.items() if h not in seed_hashes),
              "Swap outside shared search space")
        remainder = [choice for choice in choices if choice not in banned]
        rng.shuffle(remainder)
    elif mode == "retain":
        check(len(old) == len(fixed), "Unexpected search in retain mode")

    # First visits govern the assignment. Repeated visits reuse the same proposal.
    for trace in frozen["traces"]:
        for h in trace["visited"]:
            if h in mapping:
                continue
            if mode == "expand":
                for _ in range(10000):
                    extra = rng.choice(free, size=old[h].size - len(kept), replace=False).tolist()
                    proposal = tuple(sorted([*kept, *extra]))
                    if proposal not in banned:
                        break
                else:
                    raise RuntimeError("Exhausted expansion space")
            else:
                proposal = remainder.pop()
            check(proposal not in banned and len(proposal) == old[h].size, "Unmatched size or revisit")
            mapping[h] = proposal
            banned.add(proposal)
    check(set(mapping) == set(old) and len(banned) == len(old), "Distinct budget mismatch")
    shared = [c for c in old.values() if cols(c.features) in banned]
    return mapping, shared, sorted(fixed)


def control(x, y, frozen, replicate):
    check(x.index.equals(y.index), "Training alignment")
    cfg = AdaptiveConfig(**frozen["config"])
    g = frozen["grouping"]
    groups = CorrelationGroups(tuple(g["representatives"]), tuple(map(tuple, g["groups"])), g["threshold"])
    check(groups == correlation_groups(x, threshold=cfg.threshold), "Training screen or groups changed")
    seeds = tuple(map(decode, frozen["seeds"]))
    group = GroupSearchResult(cfg, groups, seeds, decode(frozen["seed"]), frozen["metadata"])
    mode = frozen["mode"]
    check(tuple(group.metadata["feature_names"]) == groups.representatives and
          group.seed in seeds and _mode(group.seed, cfg) == mode, "Changed feature order or search mode")
    evaluate, cache, corr = _evaluator(x, y, cfg, group)
    mapping, shared, initial = proposals(frozen, group, corr, replicate)
    # Scores may be reused only for identical masks on this training partition.
    cache.update({c.features: c for c in shared})
    by_id = {h: evaluate(cols) for h, cols in mapping.items()}
    check(len(cache) == len(mapping), "Evaluation count")
    masks = {}
    for i, trace in enumerate(frozen["traces"]):
        seen = [by_id[h] for h in trace["visited"]]
        masks[i] = pick(seen, mode, cfg.regret_tolerance).features
    bank, locks = _lock(x, y, masks, cfg)
    selected = bank[locks["regret_constrained_medoid"]]["features"]
    count = sum(g["evaluated"] for tr in frozen["traces"] for g in tr["history"])
    budget = dict(proposals=count, unique=len(mapping), shared_initial=len(initial),
                  discovery_fits=cfg.cv_folds * len(mapping), lock_fits=len(bank) * cfg.cv_folds,
                  mode=mode, replicate=replicate, shared_with_adaptive=len(shared),
                  new_evaluations=len(mapping) - len(shared))
    return dict(budget=budget, bank=list(bank), locks=locks, selected_features=selected, initial=initial,
                replacements={h: c.to_dict() for h, c in by_id.items()})


def verify(row, result, replicate):
    """Reconstruct the conditional visits, run winners and primary lock from sealed scores."""
    frozen = row["result"]
    budget = result["budget"]
    mapped = {h: decode(c) for h, c in result["replacements"].items()}
    old = {c["mask_hash"]: c for c in frozen["archive"]}
    check(set(mapped) == set(old) and len({c.mask_hash for c in mapped.values()}) ==
          budget["unique"] == len(old), "Distinct mask count")
    names = frozen["grouping"]["representatives"]
    for h, c in mapped.items():
        mask = bytes(int(name in c.features) for name in names)
        check(hashlib.sha256(mask).hexdigest() == c.mask_hash and
              c.size == sum(mask) == len(old[h]["features"]), "Replacement mask")
    fixed = {c["mask_hash"] for c in frozen["seeds"]}
    bank = []
    mode = frozen["mode"]
    check(len(result["bank"]) == 5, "Incomplete control bank")
    for i, (tr, candidate) in enumerate(zip(frozen["traces"], result["bank"], strict=True)):
        n = tr["history"][0]["evaluated"] if tr["history"] else 0
        if mode != "expand":
            fixed.update(tr["visited"][1:n + 1])
        best = pick([mapped[h] for h in tr["visited"]], mode, LOCK.regret_tolerance)
        folds = candidate["folds"]
        check(candidate["run_id"] == i and list(best.features) == candidate["features"] and
              len(folds) == LOCK.cv_folds and np.mean(folds) == candidate["score"], "Run winner")
        bank.append(LockingCandidate(i, candidate["features"], candidate["score"], folds,
                                     seed=LOCK.random_state, candidate_universe=row["screen"]))
    # In expansion mode the prefix check in proposals accounts for repeated seeds.
    initial = set(result["initial"])
    check((fixed == initial or (mode == "expand" and fixed <= initial)) and
          len(initial) == budget["shared_initial"] and
          all(mapped[h].mask_hash == h for h in initial), "Different initial population")
    check(budget["mode"] == mode and budget["replicate"] == replicate and
          budget["proposals"] == sum(g["evaluated"] for tr in frozen["traces"] for g in tr["history"]),
          "Proposal schedule")
    lock = lock_representative_run(bank, LOCK)
    check(lock.selected_run_id == result["locks"]["regret_constrained_medoid"] and
          lock.selected_features == result["selected_features"], "Conditional lock")
    return lock.selected_features
