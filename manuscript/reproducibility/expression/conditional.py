"""Train, score or audit three conditional search draws for each expression task."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from train_adaptive import DATASETS, HERE, PLAN, RF, TASKS, check, read, save, sha
import assess_adaptive as base
import matched
import numpy as np
import pandas as pd
from score_locked import positive_auc, synthetic_checks
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

DRAWS = (0, 1, 2)
ARMS = ("adaptive", "grouped_seed")
JOBS = [(d, part, r) for r in DRAWS for d, part in TASKS]
FILES = ["protocol.json", *[f"{d}_{i}_{r}.json" for d, i, r in JOBS]]


def protocol(source):
    base.audit(source)
    return dict(source_lock=sha(source / "locked.json"), draws=list(DRAWS), primary=0,
                comparison="Adaptive or grouped seed minus conditional uniform. Keep all draws.",
                scripts={name: sha(HERE / name) for name in
                         ("matched.py", "conditional.py", "conditional_tables.py")})


def train(source, out, workers):
    check(workers > 0, "Need at least one worker")
    out.mkdir(parents=True, exist_ok=True)
    check(not any(out.iterdir()), "Choose a new or empty directory for the conditional draws")
    plan = protocol(source)
    save(out / "protocol.json", plan)
    original, _ = base.verify(source)
    data = base.prepare()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for d, part, r in JOBS:
            key = d, part
            x, y, p = data[key]
            row = original[key]
            check((list(x), len(y), p) == (row["screen"], row["n_train"], row["p"]), "Training screen")
            jobs[pool.submit(matched.control, x, y, row["result"], r)] = (d, part, r)
        for n, job in enumerate(as_completed(jobs), 1):
            d, part, r = jobs[job]
            result = job.result()
            matched.verify(original[d, part], result, r)
            save(out / f"{d}_{part}_{r}.json", dict(dataset=d, part=part, result=result))
            print(f"Trained {n}/{len(jobs)}", d, part, r, flush=True)
    check(plan == protocol(source), "Training inputs changed")
    save(out / "locked.json", {name: sha(out / name) for name in FILES})
    print("All conditional draws frozen. No test profiles opened.")


def audit(source, out):
    check(protocol(source) == read(out / "protocol.json"), "Changed training inputs")
    check({name: sha(out / name) for name in FILES} == read(out / "locked.json"), "Changed conditional lock")


def verify(source, out):
    audit(source, out)
    original, groups = base.verify(source)
    panels = {key: {m: original[key]["chosen"][m] for m in ARMS} for key in TASKS}
    budgets, matches = [], []
    for d, part, r in JOBS:
        saved = read(out / f"{d}_{part}_{r}.json")
        check((saved["dataset"], saved["part"]) == (d, part), "Changed partition")
        result = saved["result"]
        chosen = panels[d, part]
        control = chosen[r] = matched.verify(original[d, part], result, r)
        for arm in ARMS:
            matches.append(dict(dataset=d, part=part, replicate=r, reference=arm,
                                same_panel=set(control) == set(chosen[arm]),
                                jaccard=base.jaccard(control, chosen[arm])))
        budgets.append(dict(dataset=d, part=part, **result["budget"], size=len(control),
                            same_primary=set(control) == set(chosen["adaptive"]),
                            jaccard_primary=base.jaccard(control, chosen["adaptive"])))
    return panels, groups, pd.DataFrame(budgets), pd.DataFrame(matches)


def measure(d, panels, groups):
    """Fit each ordered full panel once. Pair all bootstrap samples by participant."""
    x, y = base.training(d)
    chosen = panels[d, 0]
    models = {}
    for names in chosen.values():
        key = tuple(names)
        if key not in models:
            model = RandomForestClassifier(**RF, n_estimators=PLAN["final"]["trees"],
                                            random_state=PLAN["final"]["seed"], n_jobs=1)
            models[key] = model.fit(x[names], y)
    if d == "stjude":
        test, truth = base.stjude.load_test()
    else:
        test, truth = base.hatzis.load_test(exclude_esr1=d == "hatzis_no_esr1")
    check(x.columns.equals(test.columns) and x.index.intersection(test.index).empty, "Columns or sample IDs")
    check(set(pd.util.hash_pandas_object(x, index=False)).isdisjoint(pd.util.hash_pandas_object(test, index=False)),
          "Identical expression profiles")
    labels = truth.to_numpy()
    weights = base.weights_for(labels)
    scores = {}
    for key, model in models.items():
        check(np.array_equal(model.classes_, np.arange(truth.nunique())), "Class order")
        prob = model.predict_proba(test[list(key)])
        if prob.shape[1] == 2:
            values = positive_auc(labels, prob[:, 1], weights)
            for i in (0, 1, -1):
                target = roc_auc_score(labels, prob[:, 1], sample_weight=weights[i])
                check(abs(values[i] - target) < 1e-12, "Binary AUROC audit")
        else:
            values = base.bootstrap_auc(labels, prob, weights)
        scores[key] = values
    auc = {m: scores[tuple(names)] for m, names in chosen.items()}
    partitions = [groups[d, i] for i in range(1, 6)]
    stability = {m: base.stability([panels[d, i][m] for i in range(1, 6)], partitions, x.shape[1])
                 for m in chosen}
    details, paired = [], []
    for r in DRAWS:
        lo, hi = np.quantile(auc[r][1:], [.025, .975])
        details.append(dict(dataset=d, method="matched_uniform", train_n=len(y), test_n=len(labels),
                            p=x.shape[1], size=len(chosen[r]), test_auc=auc[r][0], lower=lo, upper=hi,
                            **stability[r], replicate=r))
    for m in ARMS:
        for r in DRAWS:
            diff = auc[m] - auc[r]
            lo, hi = np.quantile(diff[1:], [.025, .975])
            same = [set(panels[d, i][m]) == set(panels[d, i][r]) for i in range(6)]
            paired.append(dict(dataset=d, method=m, reference="matched_uniform", delta_auc=diff[0],
                               lower=lo, upper=hi, delta_size=len(chosen[m]) - len(chosen[r]),
                               delta_jaccard=stability[m]["refit_jaccard"] - stability[r]["refit_jaccard"],
                               delta_group=stability[m]["group_jaccard"] - stability[r]["group_jaccard"],
                               same_panel=same[0], identical_refits=sum(same[1:]), replicate=r))
    return details, paired, truth


def score(source, out):
    from conditional_tables import TABLES, compare, probe_tables

    check(not any((out / name).exists() for name in (*TABLES, "validation.json")), "Already assessed")
    synthetic_checks()
    panels, groups, budgets, matches = verify(source, out)
    print("All locks verified. Opening the published test partitions.", flush=True)
    records, contrasts, truth = [], [], {}
    for d in DATASETS:
        details, pairs, truth[d] = measure(d, panels, groups)
        records.extend(details)
        contrasts.extend(pairs)
    check(truth["hatzis"].equals(truth["hatzis_no_esr1"]), "Different sensitivity cohort")
    paired = pd.DataFrame(contrasts)
    probes, controls = probe_tables(panels, paired, base.hatzis.verify_annotation())
    audit(source, out)
    outputs = {"summary.csv": pd.DataFrame(records), "paired.csv": paired,
               "budgets.csv": budgets, "agreement.csv": matches,
               "Hatzis_probes.csv": probes, "Hatzis_controls.csv": controls}
    for name, table in outputs.items():
        table.to_csv(out / name, index=False)
    compare(out)
    save(out / "validation.json", dict(draws=list(DRAWS), partitions=len(TASKS), bootstrap=PLAN["bootstrap"],
                                       artifacts={name: sha(out / name) for name in ("locked.json", *TABLES)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "train", "score", "compare"))
    parser.add_argument("--source", type=Path, default=HERE / "run", help="Sealed train_adaptive.py output")
    parser.add_argument("--out", type=Path, default=HERE / "conditional", help="Separate conditional output")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.stage == "train":
        train(args.source, args.out, args.workers)
    elif args.stage == "score":
        score(args.source, args.out)
    else:
        from conditional_tables import check_reference, compare

        check_reference()
        if args.stage == "compare":
            compare(args.out)


if __name__ == "__main__":
    main()
