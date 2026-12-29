"""Replay locked training choices before opening the two independent test partitions."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

from train_adaptive import (DATASETS, FILES, HERE, LOCK, METHODS, PLAN, RF, TASKS, check,
                            hatzis, inputs, prepare, random_masks, read, save, sha, stjude, training)
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from wrapevofs.locking import LockingCandidate, jaccard, lock_representative_run
from wrapevofs.selectors.grouping import correlation_groups, paired_group_jaccard


def audit(out):
    check(read(out / "locked.json") == {name: sha(out / name) for name in FILES}, "Lock changed")
    check(read(out / "inputs.json") == inputs(), "Input drift")


def verify(out):
    audit(out)
    rows, groups = {}, {}
    partitions = prepare()
    for d, part in TASKS:
        row = read(out / f"{d}_{part}.json")
        result, chosen = row["result"], row["chosen"]
        x, y, p = partitions[d, part]
        check((row["dataset"], row["part"], row["n_train"], row["p"], row["screen"])
              == (d, part, len(y), p, list(x)), "Screen or partition mismatch")
        check(set(chosen) == set(METHODS), "Invalid method set")
        for names in chosen.values():
            check(names and len(set(names)) == len(names) and set(names) <= set(x), "Mask mismatch")
        grouping = correlation_groups(x, threshold=.90)
        check(grouping.to_dict() == result["grouping"], "Training group mismatch")
        check(chosen["grouped_seed"] == result["seed"]["features"] and
              chosen["adaptive"] == result["selected_features"] and
              chosen["seeds_only"] == row["static"]["choices"]["band"]["features"], "Choice mismatch")
        check(result["config"] == PLAN["adaptive"], "Configuration mismatch")
        selected = []
        for i, trial in enumerate(result["bank"]):
            check(trial["run_id"] == i and len(trial["folds"]) == LOCK.cv_folds and
                  np.mean(trial["folds"]) == trial["score"] and
                  set(trial["features"]) <= set(grouping.representatives), "Adaptive lock input")
            selected.append(LockingCandidate(i, trial["features"], trial["score"], trial["folds"],
                                             seed=LOCK.random_state, candidate_universe=list(x)))
        check(len(selected) == 5, "Missing adaptive runs")
        adaptive = lock_representative_run(selected, LOCK)
        check(adaptive.selected_run_id == result["locks"]["regret_constrained_medoid"] and
              adaptive.selected_features == chosen["adaptive"], "Adaptive lock mismatch")
        masks = random_masks(list(x), len(chosen["adaptive"]))
        bank = []
        for trial in row["random_bank"]:
            i, feature_set = trial["run"], trial["features"]
            check(masks[i] == feature_set and len(trial["folds"]) == LOCK.cv_folds and
                  np.mean(trial["folds"]) == trial["score"], "Random candidates")
            bank.append(LockingCandidate(i, feature_set, trial["score"], trial["folds"],
                                         seed=LOCK.random_state, candidate_universe=list(x)))
        check({c.run_id for c in bank} == set(masks), "Incomplete random bank")
        winner = lock_representative_run(bank, LOCK)
        check(winner.selected_run_id == row["random_run"] and
              winner.selected_features == chosen["random"], "Random lock mismatch")
        rows[d, part], groups[d, part] = row, grouping
    return rows, groups


def stability(masks, partitions, p):
    """All masks use original probe names. A substitution must match under both refits."""
    pairs = list(combinations(range(len(masks)), 2))
    exact = [jaccard(masks[i], masks[j]) for i, j in pairs]
    grouped = [paired_group_jaccard(masks[i], masks[j], partitions[i], partitions[j]) for i, j in pairs]
    check(all(a <= b <= 1 for a, b in zip(exact, grouped)), "Invalid paired group matching")
    counts = Counter(name for subset in masks for name in subset)
    m = len(masks)
    rate = sum(counts.values()) / (m * p)
    variance = sum(n * (m - n) for n in counts.values()) / (p * m * (m - 1))
    return dict(refit_jaccard=np.mean(exact), group_jaccard=np.mean(grouped),
                nogueira=1 - variance / (rate * (1 - rate)),
                mean_refit_size=np.mean([len(mask) for mask in masks]))


def weights_for(y):
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    weights = np.ones((PLAN["bootstrap"] + 1, len(y)), dtype=np.int32)
    for label in np.unique(y):
        ix = np.flatnonzero(y == label)
        weights[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), PLAN["bootstrap"])
    return weights


def bootstrap_auc(y, probabilities, weights):
    """Observed macro OvR AUROC followed by stratified bootstrap replicates, ties worth 0.5."""
    total = np.zeros(len(weights))
    for label, score in enumerate(probabilities.T):
        order = np.argsort(score, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
        positive = y[order] == label
        ordered = weights[:, order]
        pos = np.add.reduceat(ordered * positive, starts, axis=1)
        neg = np.add.reduceat(ordered * ~positive, starts, axis=1)
        wins = (pos * (neg.cumsum(axis=1) - neg / 2)).sum(axis=1)
        total += wins / (pos.sum(axis=1) * neg.sum(axis=1))
    auc = total / probabilities.shape[1]
    prediction = probabilities[:, 1] if probabilities.shape[1] == 2 else probabilities
    for i in (0, 1, -1):
        target = roc_auc_score(y, prediction, multi_class="ovr", average="macro", sample_weight=weights[i])
        check(abs(auc[i] - target) < 1e-12, "AUROC audit")
    return auc


def measure(d, rows, groups):
    full = rows[d, 0]
    x, y = training(d)
    models = {}
    for method in METHODS:
        names = full["chosen"][method]
        estimator = RandomForestClassifier(**RF, n_estimators=PLAN["final"]["trees"],
                                            random_state=PLAN["final"]["seed"], n_jobs=1)
        models[method] = estimator.fit(x[names], y)
    if d == "stjude":
        test, truth = stjude.load_test()
    else:
        test, truth = hatzis.load_test(exclude_esr1=d == "hatzis_no_esr1")
    check(x.columns.equals(test.columns) and x.index.intersection(test.index).empty, "Column or sample IDs")
    seen = set(pd.util.hash_pandas_object(x, index=False))
    check(not seen.intersection(pd.util.hash_pandas_object(test, index=False)), "Identical profiles")
    labels = truth.to_numpy()
    weights = weights_for(labels)
    partitions = [groups[d, i] for i in range(1, 6)]
    details, scores, pairs = {}, {}, []
    for key, model in models.items():
        names = full["chosen"][key]
        masks = [rows[d, i]["chosen"][key] for i in range(1, 6)]
        check(np.array_equal(model.classes_, np.arange(truth.nunique())), "Class order")
        scores[key] = bootstrap_auc(labels, model.predict_proba(test[names]), weights)
        details[key] = dict(dataset=d, method=key, train_n=len(y), test_n=len(labels), p=x.shape[1],
                            size=len(names), test_auc=scores[key][0],
                            **stability(masks, partitions, x.shape[1]))
    comparisons = [("adaptive", ref) for ref in METHODS if ref != "adaptive"]
    for key, ref in comparisons + [("grouped_seed", "seeds_only")]:
        diff = scores[key] - scores[ref]
        lo, hi = np.quantile(diff[1:], [.025, .975])
        pairs.append(dict(dataset=d, method=key, reference=ref, delta_auc=diff[0],
                          lower=lo, upper=hi, delta_size=details[key]["size"] - details[ref]["size"],
                          delta_jaccard=details[key]["refit_jaccard"] - details[ref]["refit_jaccard"],
                          delta_group=details[key]["group_jaccard"] - details[ref]["group_jaccard"]))
    return list(details.values()), pairs, truth


def assess(out):
    rows, groups = verify(out)
    print("Training locks verified. Opening the held-out partitions.", flush=True)
    summary, paired, targets = [], [], {}
    for d in DATASETS:
        records, comparisons, targets[d] = measure(d, rows, groups)
        summary.extend(records)
        paired.extend(comparisons)
    check(targets["hatzis"].equals(targets["hatzis_no_esr1"]), "Sensitivity cohort mismatch")
    audit(out)
    table = pd.DataFrame(summary)
    table.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    save(out / "validation.json", dict(
        training_partitions=len(rows), independent_tasks=2, sensitivity_same_people=True,
        sklearn_auc_checks=len(summary) * 3, bootstrap_draws=PLAN["bootstrap"],
        training_modes={d: [rows[d, i]["result"]["mode"] for i in range(6)] for d in DATASETS},
        artifacts={f: sha(out / f) for f in ("locked.json", "summary.csv", "paired.csv")}))
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "run")
    parser.error("Use score_locked.py for evaluation with positive-class binary scoring.")
