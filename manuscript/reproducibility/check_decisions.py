"""Reproduce Supplementary Method S1.29 and Table S45 from single-exchange records.

Run python -B check_decisions.py from the archive directory. Add --json to
print all estimates, including the outcome of each matched seed-set omission.
No model fitting, package installation or network access is required.
"""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIRST_SEEDS = tuple(range(10001, 10101, 5))
FOLDS = range(1, 6)
RULES = ("mode", "tie", "run")
SCREENS = ("svm_l1", "xgboost", "boruta_rf")

if not __debug__:
    raise RuntimeError("Run without -O to enable all checks.")


def read(name):
    return json.loads((ROOT / name).read_bytes())


def choose(k, scores, codes, distance, saved):
    """Return the first occurrence of the chosen panel under each rule."""
    assert k >= 5 and len(scores) == len(codes) == len(distance) == 5
    for i, row in enumerate(distance):
        assert len(row) == 5 and codes[i] == codes.index(codes[i])
        assert 0 <= scores[i] <= 1 and scores[i] == scores[codes[i]]
        for j, d in enumerate(row):
            assert d in (0, 1, 2) and d == distance[j][i]
            assert (d == 0) == (codes[i] == codes[j])

    # The recorded development scores determine eligibility in floating point.
    # A panel contributes once for each eligible run that returned it.
    eligible = [i for i, score in enumerate(scores) if max(scores) - score <= 0.01]
    counts = Counter(codes[i] for i in eligible)
    # Each candidate's sum includes one self-comparison of 1. Subtraction
    # of 1 and division by the common number of peers preserve the ordering
    # when there is more than one run. A sole eligible run wins directly.
    similarity = {
        i: sum(Fraction(k - distance[i][j], k + distance[i][j]) for j in eligible)
        for i in counts
    }

    def winner(criterion):
        ranking = {i: (criterion(i), scores[i]) for i in counts}
        best = max(ranking.values())
        tied = [i for i in counts if ranking[i] == best]
        # Repeated copies have already been collapsed for winner identification.
        # No two distinct winning panels in these records still tie after AUROC.
        assert len(tied) == 1, ("Unresolved score tie", tied)
        return tied[0]

    mode = winner(counts.get)
    tie = winner(lambda i: (counts[i], similarity[i]))
    run = winner(similarity.get)
    assert mode == saved["mode"] and run == saved["run"]

    # Check the exceptional nonmodal winner condition in Method S1.26.
    near = {i: sum(distance[i][j] == 1 for j in eligible) for i in counts}
    exception = (
        len(eligible) == 5
        and max(counts.values()) == 2
        and any(n == 1 and near[i] == 4 for i, n in counts.items())
        and all(near[i] == 1 for i, n in counts.items() if n == 2)
    )
    assert (counts[run] < counts[mode]) == exception
    assert tie == (mode if exception else run)
    assert distance[tie][run] == int(exception)
    return {"mode": mode, "tie": tie, "run": run}


def load_panels():
    """Keep panel codes within each training condition, never across conditions."""
    groups = {label: defaultdict(dict) for label in ("TCGA", "cv", "site")}
    banks = read("tcga_exchange/banks.json")
    membership = read("tcga_exchange/membership.json")
    for bank, rec in zip(banks, membership, strict=True):
        if bank["operator"] != "single":
            continue
        masks = list(map(frozenset, rec["masks"]))
        assert all(len(p) == bank["k"] for p in masks)
        assert [masks.index(p) for p in masks] == bank["panel"]
        assert [[len(p - q) for q in masks] for p in masks] == bank["distance"]
        choices = choose(bank["k"], bank["scores"], bank["panel"],
                         bank["distance"], bank["selection"])
        condition = bank["repeat"], bank["screen"], bank["fold"]
        by_seed = groups["TCGA"][condition]
        assert bank["first"] not in by_seed
        by_seed[bank["first"]] = {r: masks[i] for r, i in choices.items()}

    for split in read("cohort/results/bank_audit.json"):
        condition = split["repeat"], split["fold"]
        design = "site" if split["repeat"] == 3 else "cv"
        by_seed = groups[design][condition]
        for bank in split["banks"]:
            if bank["operator"] != "single":
                continue
            choices = choose(8, bank["dev"], bank["code"], bank["distance"], bank["indices"])
            # The GSE7390 records supply the two original winners' membership.
            # We first identify the restricted winner from the full distance
            # matrix above, then retrieve its verified feature set by panel code.
            masks = {}
            for rule in ("mode", "run"):
                panel = frozenset(bank["arms"][rule])
                assert len(panel) == 8
                assert masks.setdefault(choices[rule], panel) == panel
            i, j = choices["mode"], choices["run"]
            assert len(masks[i] - masks[j]) == bank["distance"][i][j]
            assert choices["tie"] in masks and bank["first"] not in by_seed
            by_seed[bank["first"]] = {r: masks[i] for r, i in choices.items()}

    assert set(groups["TCGA"]) == set(product((1, 2), SCREENS, FOLDS))
    assert set(groups["cv"]) == set(product((1, 2), FOLDS))
    assert set(groups["site"]) == set(product((3,), FOLDS))
    return groups


def summarise(conditions):
    """Count replacements for the same seed-set pairs under all three rules."""
    changes = Counter()
    rows = []
    for panel in conditions.values():
        assert tuple(sorted(panel)) == FIRST_SEEDS
        for selected in panel.values():
            for r, s in (("mode", "run"), ("mode", "tie"), ("tie", "run")):
                changes[r + "_vs_" + s] += int(selected[r] != selected[s])
        for i, j in combinations(FIRST_SEEDS, 2):
            d = [len(panel[i][r] - panel[j][r]) for r in RULES]
            assert all(len(panel[i][r]) == len(panel[j][r]) for r in RULES)
            assert max(d) <= 2
            rows.append((i, j, *d))

    n = len(rows)
    assert n == len(conditions) * 190
    mode, tie, run = [sum(row[k] for row in rows) for k in (2, 3, 4)]
    # The ratio is defined here because all three observed net reductions
    # are nonzero. It is specific to this ordered change in the decision rule.
    assert mode != run
    differences = {}
    for first in FIRST_SEEDS:
        # Omit the same five-seed set across all conditions and both rules.
        delta = [r - m for i, j, m, _, r in rows if first not in (i, j)]
        assert len(delta) == 171 * len(conditions)
        differences[str(first)] = Fraction(sum(delta), len(delta))
    assert sum(differences.values()) / len(FIRST_SEEDS) == Fraction(run - mode, n)
    values = differences.values()
    return {
        "banks": len(conditions) * len(FIRST_SEEDS),
        "different_selections": dict(changes),
        "pairs": n,
        "totals_mode_tie_run": [mode, tie, run],
        "means_mode_tie_run": [total / n for total in (mode, tie, run)],
        "tie_contribution": (mode - tie) / (mode - run),
        "run_minus_mode": (run - mode) / n,
        "equal_pairs": sum(m == r for _, _, m, _, r in rows),
        "leave_one_seed_set_out_range": [float(min(values)), float(max(values))],
        "leave_one_seed_set_out": {key: float(v) for key, v in differences.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print all checked values")
    args = parser.parse_args()
    results = {label: summarise(group) for label, group in load_panels().items()}
    # Reconcile the two original arms with the separate exchange summaries.
    seen = set()
    for name in ("tcga_exchange/summary.csv", "cohort/results/summary.csv"):
        with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                label, rule = row["design"], row["rule"]
                if row["operator"] != "single" or rule not in ("mode", "run"):
                    continue
                assert (label, rule) not in seen
                seen.add((label, rule))
                mean = results[label]["means_mode_tie_run"][RULES.index(rule)]
                assert abs(mean - float(row["mean_replacements"])) < 1e-12
    assert seen == set(product(results, ("mode", "run")))
    assert results == read("decision_checks.json"), "Table S45 record mismatch"
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for label, result in results.items():
            print(label, result["pairs"], "pairs, totals (mode, tie, run)",
                  result["totals_mode_tie_run"], "omission range",
                  result["leave_one_seed_set_out_range"])
            omitted = result["leave_one_seed_set_out"]
            print(label, "negative", sum(v < 0 for v in omitted.values()),
                  "zero", sum(v == 0 for v in omitted.values()),
                  "positive first seeds", [s for s, v in omitted.items() if v > 0])
        print("Verified Table S45 and all 20 seed-set omissions in each design.")


if __name__ == "__main__":
    main()
