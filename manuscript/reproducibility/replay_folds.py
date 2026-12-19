"""Replay 42 banks under four historical rules plus 3 omissions and 27 reweightings."""
from collections import Counter
import csv
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
from replay_decisions import choose, replay

ROOT = Path(__file__).resolve().parent
RULES = {
    "highest_locking_score": 1,
    "legacy_top3_medoid": 3,
    "unrestricted_medoid": 5,
    "regret_constrained_medoid": None,
}
LIMIT = "regret_constrained_medoid"


def winner(b, scores, rule, order):
    k = RULES[rule]
    rank = sorted(range(5), key=lambda i: (-scores[i], i))
    pool = rank[:k] if k else [i for i in rank if max(scores) - scores[i] <= .01]
    # Distinct panels must differ in development score to replay without feature hashes.
    for i, j in combinations(range(5), 2):
        assert (scores[i] == scores[j]) == (b["panel"][i] == b["panel"][j])
    # Historical top-k controls use a floating-point mean in the original summation order.
    # The corrected constrained rule ranks the exact rational mean before score.
    def key(i):
        peers = [Fraction(*b["overlap"][i][j]) for j in order if j in pool and j != i]
        if k:
            total = 0.0
            for a in peers:
                total += float(a)
            total /= max(1,len(peers))
        else:
            total = sum(peers)
        return (total, scores[i], -i)
    return max(pool, key=key)


def audit():
    assert __debug__, "Assertions must be enabled."
    data = json.loads((ROOT/"candidate_overlap.json").read_bytes())["TCGA and AMP-AD"]
    records = json.loads((ROOT/"development_folds.json").read_bytes())
    with (ROOT/"reweighting.csv").open(encoding="utf8", newline="") as f:
        expected = {(r["bank_id"].lower(), r["rule"], r["scheme"]): r for r in csv.DictReader(f)}
    with (ROOT/"vote_audit.csv").open(encoding="utf8", newline="") as f:
        names = [row["condition"] for row in csv.DictReader(f) if row["group"] == "TCGA and AMP-AD"]
    assert len(data) == len(records) == len(names) == 42 and len(expected) == 336
    changed = []
    events = Counter()
    schemes = {"omit": list(combinations(range(3), 2)), "bootstrap": list(product(range(3), repeat=3))}
    for name, b, rec in zip(names, data, records, strict=True):
        assert rec["condition"] == name
        folds, labels = rec["folds"], b["panel"]
        order = rec["summation_order"]
        assert sorted(order) == list(range(5))
        assert set(rec["saved_runs"]) == set(RULES)
        assert all(len(v) == 3 and all(0 <= x <= 1 for x in v) for v in folds)
        scores = [sum(v)/3 for v in folds]
        assert all(abs(a-bb)<1e-12 for a,bb in zip(scores,b["score"],strict=True))
        for rule in RULES:
            original = rec["saved_runs"][rule]
            assert winner(b, scores, rule, order) == original, (name, rule)
            events["locks"] += 1
            if rule == LIMIT:
                assert labels[original] == b["selected"] == choose(b, range(5))
                if max(scores) > scores[original]:
                    changed.append(b)
            for scheme, draws in schemes.items():
                kept = excess = 0
                for draw in draws:
                    # Match the archived averaging order. Count all 27 ordered draws.
                    s = [sum(v[f] for f in sorted(draw))/len(draw) for v in folds]
                    pick = winner(b, s, rule, order)
                    kept += int(labels[pick] == labels[original])
                    excess += int(max(s) - s[pick] > .01 + 1e-12)
                    events[scheme] += 1
                ref = expected[name, rule, scheme]
                assert abs(kept/len(draws) - float(ref["retention"])) < 1e-12, (name, rule, scheme, "retention")
                assert abs(excess/len(draws) - float(ref["excess"])) < 1e-12, (name, rule, scheme, "excess")
    assert events == Counter(locks=168, omit=504, bootstrap=4536)
    subset = replay(changed)
    assert [subset[k] for k in ["banks","available_3","retained_3","available_4","retained_4"]] == [7,54,39,31,27]
    print("Verified 168 recorded run choices, 504 omissions and 4,536 weighted choices.")
    print("Seven departures from best. Conditional retention 39/54 and 27/31.")


if __name__ == "__main__":
    audit()
