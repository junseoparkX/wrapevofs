"""Recompute every exchange overlap from coded feature membership using only Python."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from itertools import combinations, product
import json
import math
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O to enable all checks.")

HERE = Path(__file__).resolve().parent
OPS = ("single", "double")
RULES = ("run", "mode", "best", "unique", "start")
REPEATS = (1, 2)
SCREENS = ("svm_l1", "xgboost", "boruta_rf")
FOLDS = range(1, 6)
SEEDS = range(10001, 10101, 5)


def read(path):
    return json.loads(path.read_bytes())


def table(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def key(bank):
    return tuple(bank[x] for x in ("operator", "repeat", "fold", "screen", "first"))


def choose(panels, scores):
    """Use exact Jaccard sums. Distinct panels have distinct scores in these banks."""
    assert len(panels) == len(scores) == 5 and all(0 <= s <= 1 for s in scores)
    for i, j in combinations(range(5), 2):
        assert (panels[i] == panels[j]) == (scores[i] == scores[j])
    eligible = [i for i, s in enumerate(scores) if max(scores) - s <= .01]
    copies = Counter(panels.index(panels[i]) for i in eligible)

    def similarity(i, peers):
        return sum(Fraction(len(panels[i] & panels[j]), len(panels[i] | panels[j]))
                   for j in peers)

    def pick(criterion):
        return max(copies, key=lambda i: (criterion(i), scores[i]))

    return dict(run=pick(lambda i: similarity(i, eligible)), mode=pick(copies.get),
                best=pick(scores.__getitem__), unique=pick(lambda i: similarity(i, copies)))


def selections(banks, records, *, coded):
    assert type(records) is list and len(records) == len(banks) == 1200
    todo = set(product(OPS, REPEATS, FOLDS, SCREENS, SEEDS))
    starts, selected = {}, {}
    domains = defaultdict(set)
    for bank, rec in zip(banks, records):
        op, r, f, screen, first = key(bank)
        todo.remove(key(bank))
        assert type(rec) is dict and set(rec) == {"start", "masks"}
        assert type(rec["masks"]) is list and len(rec["masks"]) == 5
        k = bank["k"]
        assert 6 <= k <= 8
        for row in [rec["start"], *rec["masks"]]:
            assert type(row) is list and len(set(row)) == len(row) == k
            if coded:
                assert all(type(v) is int and 1 <= v <= 4800 for v in row)
                assert row == sorted(row)
                domains[r, screen].update(row)
        start = frozenset(rec["start"])
        assert starts.setdefault((r, f, screen), start) == start
        panels = list(map(frozenset, rec["masks"]))
        assert [panels.index(p) for p in panels] == bank["panel"]
        assert [[len(p - q) for q in panels] for p in panels] == bank["distance"]
        assert [len(p - start) for p in panels] == bank["start_distance"]
        assert all(n in (0, 1 if op == "single" else 2) for n in bank["start_distance"])
        choices = choose(panels, bank["scores"])
        assert choices == bank["selection"]
        selected[op, r, screen, f, first, "start"] = start
        for rule, i in choices.items():
            selected[op, r, screen, f, first, rule] = panels[i]
    assert not todo
    if coded:
        assert len(domains) == 6
        assert all(ids == set(range(1, len(ids) + 1)) for ids in domains.values())
    return selected


def verify(records, *, coded=True):
    selected = selections(read(HERE / "banks.json"), records, coded=coded)
    # Construct the grid independently: no lookup of expected intersection counts.
    todo = {(kind, op, rule, r, x, fixed, i, j)
            for kind, fixed_values, varying in (("seed", FOLDS, SEEDS), ("fold", SEEDS, FOLDS))
            for op, rule, r, x, fixed in product(OPS, RULES, REPEATS, SCREENS, fixed_values)
            for i, j in combinations(varying, 2)}
    assert len(todo) == 69000
    counts = Counter()
    stats = defaultdict(Counter)
    for row in table("pairs.csv"):
        kind, op, rule, x = [row[n] for n in ("comparison", "operator", "rule", "screen")]
        r, fixed, i, j = [int(row[n]) for n in ("repeat", "fixed", "left", "right")]
        todo.remove((kind, op, rule, r, x, fixed, i, j))

        def panel(v):
            f, s = (fixed, v) if kind == "seed" else (v, fixed)
            return selected[op, r, x, f, s, rule]

        a, b = panel(i), panel(j)
        intersection, union = len(a & b), len(a | b)
        assert (intersection, union) == (int(row["intersection"]), int(row["union"]))
        counts[kind] += 1
        out = stats[op, rule]
        out[kind] += 1
        out[kind + "_J"] += Fraction(intersection, union)
        if kind == "seed":
            assert len(a) == len(b)
            diff = len(a - b)
            out["mean_replacements"] += diff
            out["n" + str(diff)] += 1
            out["exact"] += int(a == b)
    assert not todo and counts == {"seed": 57000, "fold": 12000}
    for row in table("summary.csv"):
        out = stats.pop((row["operator"], row["rule"]))
        assert out["seed"] == 5700 and out["fold"] == 1200
        for q in ("mean_replacements", "exact", "seed_J", "fold_J"):
            n = out["fold" if q == "fold_J" else "seed"]
            assert math.isclose(float(out[q] / n), float(row[q]), rel_tol=0, abs_tol=1e-12)
        assert row["exact_match"] == row["exact"]
        for n in range(5):
            assert out[f"n{n}"] == int(row[f"n{n}"])
    assert not stats
    print("Verified 1,200 banks and 10 decision summaries from "
          + ("coded" if coded else "controlled") + " membership.")
    print("Reconstructed intersections and unions for 57,000 seed pairs and 12,000 fold pairs.")


if __name__ == "__main__":
    verify(read(HERE / "membership.json"))

