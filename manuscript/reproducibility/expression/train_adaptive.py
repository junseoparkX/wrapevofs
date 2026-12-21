"""Stage 4 development. Freeze choices on training rows without parsing test members."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "software/src"
sys.path.insert(0, str(PACKAGE))

import hatzis
import stjude
from stjude import check, sha
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV, RFE
from sklearn.model_selection import StratifiedKFold
from wrapevofs.adaptive import AdaptiveConfig, run_adaptive_search
from wrapevofs.config import LockingConfig
from wrapevofs.consensus import ConsensusConfig, run_consensus_search
from wrapevofs.locking import lock_representative_run, score_candidate_feature_sets

DATASETS = ("stjude", "hatzis", "hatzis_no_esr1")
TASKS = [(d, part) for part in range(6) for d in DATASETS]
METHODS = ("rfecv_only", "seeds_only", "grouped_seed", "adaptive", "random", "rfe_matched")
FILES = ["inputs.json", *[f"{d}_{part}.json" for d, part in TASKS]]
RF = dict(class_weight="balanced", max_depth=12, min_samples_leaf=2, bootstrap=True)
STATIC = ConsensusConfig(population_size=4, generations=1)
LOCK = LockingConfig(enabled=True, strategy="regret_constrained_medoid", regret_tolerance=.01,
                     cv_folds=3, random_state=342, locking_metric="macro_ovr_auroc")
PLAN = dict(
    datasets=list(DATASETS), methods=list(METHODS), train_seed=20261211, screen=60,
    outcomes="St Jude seven-class ALL subtype. Hatzis ER by IHC only (N=0, P=1), omit all other states.",
    sensitivity="Hatzis without nine direct GPL96 ESR1 probes before ranking. Same people, not a third cohort.",
    transform="Within-sample rank/p. Refit ANOVA screen on each training partition.",
    refits="Full training and five stratified 4/5 training subsets. Mean pairwise Jaccard of probe IDs, "
           "paired two-partition group Jaccard and Nogueira on original probe universe.",
    comparison="Adaptive minus grouped seed, plus RFECV, ungrouped seed, random and matched-size RFE. No test selection.",
    rf=RF, rfecv=dict(trees=64, folds=3, seed=42, min_features=5, step=5, maximum="screened p"),
    static=asdict(STATIC), random_lock=asdict(LOCK), random_masks=5, random_seed=42, lock_trees=64,
    random="Five uniform masks at the adaptive size on the ANOVA screen with matched medoid lock.",
    adaptive=asdict(AdaptiveConfig()),
    final=dict(trees=500, seed=51100), bootstrap=2000, bootstrap_seed=20261211,
    inference="Test AUROC (macro one-vs-rest for multiclass), descriptive paired stratified 95% "
              "percentile intervals conditional on fitted models.",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def inputs():
    modules = ("adaptive.py", "group_search.py", "selectors/grouping.py", "consensus.py",
               "selectors/consensus.py", "pareto.py", "selectors/nsga2.py", "selectors/stability.py",
               "selectors/genetic_rf.py", "selectors/swap_evolution.py", "config.py", "locking.py",
               "_scoring.py")
    scripts = ("score_locked.py", "train_adaptive.py", "assess_adaptive.py", "hatzis.py", "stjude.py")
    check(sha(stjude.ARCHIVE) == stjude.SHA256, "St Jude archive drift")
    for key in hatzis.DIGESTS:
        hatzis.checked_path(key)  # Verify compressed bytes. No access to the test matrix.
    return dict(plan=PLAN, scripts={s: sha(HERE / s) for s in scripts},
                modules={m: sha(PACKAGE / "wrapevofs" / m) for m in modules},
                versions=[platform.python_version(), np.__version__, pd.__version__,
                          sklearn.__version__, scipy.__version__],
                stjude=dict(source=stjude.SOURCE, archive=stjude.URL, paper=stjude.PAPER,
                            digest=stjude.SHA256, labels=list(stjude.LABELS)),
                hatzis=dict(archives=hatzis.URLS, digests=hatzis.DIGESTS, paper=hatzis.PAPER,
                            labels=hatzis.LABELS, direct_esr1=list(hatzis.ESR1)))


def training(dataset):
    if dataset == "stjude":
        return stjude.load_training()
    check(dataset in DATASETS, "Unknown dataset")
    return hatzis.load_training(exclude_esr1=dataset == "hatzis_no_esr1")


def prepare():
    """Screen per split, retaining only small training matrices for the worker pool."""
    partitions = {}
    for dataset in DATASETS:
        x, y = training(dataset)
        folds = StratifiedKFold(5, shuffle=True, random_state=PLAN["train_seed"])
        groups = [np.arange(len(y)), *(idx for idx, _ in folds.split(x, y))]
        for part, ix in enumerate(groups):
            labels = y.iloc[ix]
            screened = stjude.screen(x.iloc[ix], labels, PLAN["screen"])
            partitions[dataset, part] = (screened, labels, x.shape[1])
        del x, y
    return partitions


def random_masks(names, k):
    rng = np.random.default_rng(PLAN["random_seed"])
    masks = {}
    for i in range(PLAN["random_masks"]):
        indices = sorted(rng.choice(len(names), size=k, replace=False))
        masks[i] = [names[j] for j in indices]
    check(len(set(tuple(s) for s in masks.values())) == len(masks), "Repeated random mask")
    return masks


def fit(key, x, y, p):
    dataset, part = key
    result = run_adaptive_search(x, y).to_dict()
    static = run_consensus_search(x, y, config=STATIC)
    chosen = dict(adaptive=result["selected_features"], grouped_seed=result["seed"]["features"],
                  seeds_only=list(static.choices["band"].features))
    masks = random_masks(list(x), len(chosen["adaptive"]))
    bank = score_candidate_feature_sets(
        x, y, masks, locking_metric=LOCK.locking_metric, cv_folds=LOCK.cv_folds,
        random_state=LOCK.random_state, rf_params=dict(RF, n_estimators=PLAN["lock_trees"]),
        n_jobs=1, run_seeds={i: LOCK.random_state for i in masks})
    random = lock_representative_run(bank, LOCK)
    chosen["random"] = list(random.selected_features)
    ref = PLAN["rfecv"]
    estimator = RandomForestClassifier(**RF, n_estimators=ref["trees"], random_state=ref["seed"], n_jobs=1)
    cv = StratifiedKFold(ref["folds"], shuffle=True, random_state=ref["seed"])
    fitted = RFECV(estimator, cv=cv, min_features_to_select=ref["min_features"], step=ref["step"],
                   scoring="roc_auc" if y.nunique() == 2 else "roc_auc_ovr", n_jobs=1).fit(x, y)
    chosen["rfecv_only"] = x.columns[fitted.support_].tolist()
    # The same-size control is a post hoc addition to the original protocol.
    control = RFE(estimator, n_features_to_select=len(chosen["adaptive"]), step=ref["step"]).fit(x, y)
    chosen["rfe_matched"] = x.columns[control.support_].tolist()
    return dict(dataset=dataset, part=part, n_train=len(y), p=p, screen=list(x), result=result,
                chosen=chosen, static=static.to_dict(), random_run=random.selected_run_id,
                random_bank=[dict(run=c.run_id, features=c.features, folds=list(c.fold_locking_scores),
                                  score=c.locking_score) for c in bank])


def train(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    check(not any(out.iterdir()), "Use a new directory for each development run")
    start = inputs()
    save(out / "inputs.json", start)
    print("Plan and source digests frozen. Preparing training folds.", flush=True)
    parts = prepare()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(fit, key, *parts[key]) for key in TASKS]):
            row = future.result()
            name = f"{row['dataset']}_{row['part']}"
            save(out / (name + ".json"), row)
            print("Completed", name, flush=True)
    check(inputs() == start, "Input drift")
    save(out / "locked.json", {f: sha(out / f) for f in FILES})
    print("All decisions frozen.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "run")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    train(args.out, args.workers)
