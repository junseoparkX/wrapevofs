"""Vary proposal seeds on one development set. See REPEAT_SEARCH.md.

Use only development rows. The fixed-size exercise compares decisions, and
the development score is not an estimate of out-of-sample performance.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Run without -O to enable the reproducibility checks.")
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "software/src"), str(ROOT / "exchange_distance")]
from wrapevofs.adaptive import AdaptiveConfig, _evaluator, _lock, _mode
from wrapevofs.group_search import run_group_search
from wrapevofs.pareto import _choices, _frontier
from wrapevofs.selectors.swap_evolution import evolve_swaps
from two_swap import search

FIRST = list(range(10001, 10101, 5))
RULES = ("run", "mode", "best", "unique", "start")
CFG = AdaptiveConfig(band_min=8, band_max=8, core_size=4, random_state=42,
                     locking_seed=342, population_size=4, generations=3, n_jobs=1)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def development(csv_file):
    """Use a fixed synthetic development sample or an already transformed CSV."""
    if csv_file is None:
        rng = np.random.default_rng(431)
        data = rng.standard_normal((160, 32))
        y = (data[:, :6].sum(axis=1) + rng.normal(0, 2.5, len(data)) > 0).astype(int)
        return pd.DataFrame(data, columns=[f"x{i:03d}" for i in range(32)]), pd.Series(y)
    with csv_file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if (header.count("label") != 1 or len(header) != len(set(header))
                or any(not col.strip() for col in header)):
            raise ValueError("Supply one label field and unique, nonempty predictor names.")
        if any(len(row) != len(header) for row in reader):
            raise ValueError("Every CSV row must match the header.")
    table = pd.read_csv(csv_file, encoding="utf-8-sig", dtype={"label": str},
                        float_precision="round_trip")
    labels = table.pop("label")
    if (labels.isna().any() or labels.str.strip().eq("").any()
            or labels.nunique() < 2 or labels.value_counts().min() < 4):
        raise ValueError("Supply at least two classes and four complete development rows per class.")
    y = pd.Series(pd.factorize(labels, sort=True)[0])
    x = table.astype(float)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Use a finite numeric predictor matrix.")
    return x, y


def folds(y, seed):
    """Hash the complete ordered validation-index lists without exporting labels."""
    labels = pd.factorize(y)[0]
    cv = StratifiedKFold(CFG.cv_folds, shuffle=True, random_state=seed)
    return digest([v.tolist() for _, v in cv.split(np.zeros(len(y)), labels)])


def choose(rows, universe, package_winner):
    """Apply all four decisions to identical candidates with exact Jaccard sums."""
    panels = [frozenset(row["features"]) for row in rows]
    scores = [row["score"] for row in rows]
    legal = [i for i, s in enumerate(scores) if max(scores) - s <= CFG.regret_tolerance]
    freq = Counter(panels.index(panels[i]) for i in legal)

    def tie(i):
        mask = np.array([f in panels[i] for f in universe], dtype=np.uint8)
        return -scores[i], len(panels[i]), sha256(mask.tobytes()).hexdigest()

    def pick(criterion):
        return min(freq, key=lambda i: (-criterion(i), tie(i)))

    def similarity(i, peers):
        return sum(Fraction(len(panels[i] & panels[j]), len(panels[i] | panels[j]))
                   for j in peers)

    winners = dict(run=pick(lambda i: similarity(i, legal)), mode=pick(freq.get),
                   best=pick(scores.__getitem__), unique=pick(lambda i: similarity(i, freq)))
    assert panels[winners["run"]] == panels[package_winner]
    winners["run"] = package_winner
    return legal, winners


def pair_table(banks, start):
    """An equal-size replacement is one removal plus its corresponding addition."""
    for rule in RULES:
        def selected(bank):
            if rule == "start":
                return set(start)
            return set(bank["runs"][bank["selected_run"][rule]]["features"])
        for a, b in combinations(banks, 2):
            x, y = selected(a), selected(b)
            if len(x) != len(y):
                raise ValueError("For unequal sizes report additions and removals separately.")
            yield dict(rule=rule, left=a["first_seed"], right=b["first_seed"],
                       replacements=len(x - y), exact=int(x == y),
                       jaccard=len(x & y) / len(x | y))


def verify(report):
    fixed, banks = report["fixed"], report["banks"]
    assert len(banks) == 20 and [b["first_seed"] for b in banks] == FIRST
    assert fixed["config"] == asdict(CFG)
    start, core = set(fixed["start"]), set(fixed["protected"])
    assert len(start) == 8 and len(core) == 4 and core <= start
    representatives = set(fixed["representatives"])
    assert len(representatives) >= 12 and start <= representatives <= set(fixed["screen"])
    assert fixed["search_forest_seeds"] == [42, 43, 44] and fixed["rescore_forest_seed"] == 342
    assert all(len(bytes.fromhex(fixed[k])) == 32 for k in ("search_split_hash", "rescore_split_hash"))
    assert fixed["operator"] in ("single", "double")
    step = 1 if fixed["operator"] == "single" else 2
    scores = {}
    for bank in banks:
        assert bank["fixed_hash"] == digest(fixed)
        assert len(bank["runs"]) == 5
        for offset, run in enumerate(bank["runs"]):
            assert run["proposal_seed"] == bank["first_seed"] + offset
            assert run["proposal_count"] == 12
            panel = frozenset(run["features"])
            assert len(panel) == len(run["features"]) == 8 and core <= panel <= representatives
            assert len(panel - start) in (0, step)
            assert len(bytes.fromhex(run["proposal_path_hash"])) == 32
            assert 0 <= run["score"] <= 1 and len(run["fold_scores"]) == CFG.cv_folds
            assert abs(sum(run["fold_scores"]) / CFG.cv_folds - run["score"]) < 1e-12
            assert scores.setdefault(panel, run["fold_scores"]) == run["fold_scores"]
        eligible, picks = choose(bank["runs"], fixed["screen"], bank["selected_run"]["run"])
        assert bank["eligible"] == eligible and bank["selected_run"] == picks
    pairs = list(pair_table(banks, fixed["start"]))
    summary = {}
    for rule in RULES:
        group = [a for a in pairs if a["rule"] == rule]
        assert len(group) == 190
        assert all(0 <= a["replacements"] <= 2*step for a in group)
        summary[rule] = dict(pairs=len(group), **{
            k: sum(a[k] for a in group) / len(group)
            for k in ("replacements", "exact", "jaccard")})
    assert summary["start"]["replacements"] == 0
    return pairs, summary


def run(x, y, op):
    # Everything above the outer loop is fixed for this training condition.
    x = x.loc[:, x.nunique() > 1]
    if x.shape[1] < 12:
        raise ValueError("At least twelve nonconstant predictors are needed for this example.")
    scores = f_classif(x, y)[0]
    order = np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")[:60]
    x = x.iloc[:, np.sort(order)].copy()
    grouped = run_group_search(x, y, config=CFG)
    names = grouped.grouping.representatives
    if len(names) < 12:
        raise ValueError("This fixed-size demonstration needs at least twelve correlation groups.")
    index = {name: i for i, name in enumerate(names)}
    origin = {index[n] for n in grouped.seed.features}
    protected = {index[n] for n in grouped.metadata["core_features"]}
    drops = tuple(sorted(origin - protected))
    adds = tuple(i for i in range(len(names)) if i not in origin)
    assert len(origin) == 8 and len(drops) == 4 and len(protected) == 4
    assess, _, _ = _evaluator(x, y, CFG, grouped)

    def fixed_inputs():
        return dict(operator=op, screen=x.columns.tolist(), representatives=list(names), config=asdict(CFG),
                    start=list(grouped.seed.features), protected=list(grouped.metadata["core_features"]),
                    search_split_hash=folds(y, CFG.random_state),
                    rescore_split_hash=folds(y, CFG.locking_seed),
                    search_forest_seeds=[CFG.random_state+i for i in range(CFG.cv_folds)],
                    rescore_forest_seed=CFG.locking_seed,
                    automatic_branch_at_size_eight=_mode(grouped.seed, CFG))

    fixed = fixed_inputs()
    banks = []
    for first in FIRST:
        masks, run_info = {}, []
        for j in range(5):
            seed = first + j
            seen = [grouped.seed]

            def visit(pair):
                remove, add = pair if op == "double" else ((pair[0],), (pair[1],))
                cols = (origin - set(remove)) | set(add)
                assert len(cols) == 8 and protected <= cols
                assert len(cols - origin) == (1 if op == "single" else 2)
                cand = assess(cols)
                seen.append(cand)
                return cand.costs

            if op == "single":
                evolve_swaps(drops, adds, visit, population_size=CFG.population_size,
                             generations=CFG.generations, random_state=seed)
            else:
                search(drops, adds, visit, CFG.population_size, CFG.generations, seed, "double")
            assert len(seen) == len(set(c.features for c in seen)) == 13
            front = _frontier(tuple(seen))
            masks[j] = _choices(front, front, None, CFG.regret_tolerance)["band"].features
            run_info.append(dict(proposal_seed=seed, proposal_count=len(seen)-1,
                                 proposal_path_hash=digest([c.mask_hash for c in seen[1:]])))
        scored, locks = _lock(x, y, masks, CFG)
        # _lock's default run labels refer to a standard five-run call.
        # Store the actual proposal seeds passed above, separately from forest seeds.
        for j, record in enumerate(scored):
            assert record["run_id"] == j
            run_info[j].update(features=list(record["features"]), score=record["score"],
                               fold_scores=record["folds"])
        eligible, selected = choose(run_info, x.columns, locks["regret_constrained_medoid"])
        banks.append(dict(first_seed=first, fixed_hash=digest(fixed_inputs()),
                          runs=run_info, eligible=eligible, selected_run=selected))
    return dict(fixed=fixed, banks=banks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Development features and one column named label")
    parser.add_argument("--operator", choices=("single", "double"), default="single")
    parser.add_argument("--out", type=Path, required=True, help="A new, private output directory")
    parser.add_argument("--check", action="store_true", help="Verify saved decisions without fitting")
    args = parser.parse_args()
    if args.check:
        if args.csv:
            parser.error("--check uses only the existing output directory")
        report = json.loads((args.out / "decisions.json").read_bytes())
        pairs, summary = verify(report)
        assert json.loads((args.out / "summary.json").read_bytes()) == summary
        with (args.out / "pairs.csv").open(encoding="utf-8", newline="") as stream:
            assert list(csv.DictReader(stream)) == [{k:str(v) for k, v in row.items()} for row in pairs]
    else:
        if args.out.exists():
            parser.error("Use a new output folder, or --check for saved decisions.")
        x, y = development(args.csv)
        report = run(x, y, args.operator)
        pairs, summary = verify(report)
        args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
        with (args.out / "pairs.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=pairs[0].keys())
            writer.writeheader()
            writer.writerows(pairs)
        for name, value in (("decisions",report), ("summary",summary)):
            with (args.out / f"{name}.json").open("x", encoding="utf-8") as stream:
                json.dump(value, stream, indent=2, allow_nan=False)
                stream.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
