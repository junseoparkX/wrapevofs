"""Artificial paired scenarios and train-only comparisons used by review.py."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "software/src"))
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, RFECV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from wrapevofs import run_adaptive_search
from wrapevofs.adaptive import _evaluator, _lock
from wrapevofs.pareto import _frontier, _choices

SCENARIOS = ("additive", "correlated", "interaction", "correlated_interaction")
ARMS = ("matched_0", "matched_1", "matched_2")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def draw(scenario, replicate, *, test=False):
    """Draw the training or the independent test sample, returning truth separately."""
    require(scenario in SCENARIOS and type(replicate) is int and replicate >= 0, "bad draw")
    layout, train_seed, test_seed = np.random.SeedSequence([20261211, replicate]).spawn(3)
    layout = np.random.default_rng(layout)
    labels = [f"x{j:04d}" for j in layout.permutation(1000)]
    perm = layout.permutation(1000)
    rng = np.random.default_rng(test_seed if test else train_seed)
    n = 600 if test else 240
    x = rng.normal(size=(n, 1000))
    noise = rng.normal(size=n)
    has_pairs = "interaction" in scenario
    direct = 6 if has_pairs else 10
    eta = x[:, :direct:2].sum(axis=1) - x[:, 1:direct:2].sum(axis=1)
    if has_pairs:
        eta += np.sqrt(2.) * (x[:, 6] * x[:, 7] - x[:, 8] * x[:, 9])
    y = pd.Series((eta / np.sqrt(10.) + noise > 0).astype(int), name="target")
    groups = [[labels[j]] for j in range(10)]
    if scenario.startswith("correlated"):
        for j in range(10):
            cols = slice(10 + 3*j, 13 + 3*j)
            x[:, cols] = .95*x[:, j:j+1] + np.sqrt(1.-.95**2)*x[:, cols]
            groups[j] += labels[cols]
    truth = dict(signals=labels[:10], groups=groups, pairs=[labels[6:8], labels[8:10]] if has_pairs else [])
    return pd.DataFrame(x[:, perm], columns=[labels[i] for i in perm]), y, truth


def screen(x, y):
    top = np.argsort(-np.nan_to_num(f_classif(x, y)[0], nan=-np.inf), kind="stable")[:60]
    return x.iloc[:, np.sort(top)]


def forest(n, seed):
    return RandomForestClassifier(n_estimators=n, class_weight="balanced", random_state=seed,
                                  max_depth=12, min_samples_leaf=2, n_jobs=1)


def reselect(x, y, schedules):
    """Replay fixed random proposals, computing all fitness and locking scores afresh."""
    model = run_adaptive_search(x, y)
    cfg = model.config
    ensure = model.grouped
    evaluate, _, _ = _evaluator(x, y, cfg, ensure)
    masks = {"adaptive": list(model.selected_features), "group_seed": list(ensure.seed.features)}
    require(model.mode in {"exchange", "expand"} and set(schedules) == set(ARMS), "unknown control")
    for arm in ARMS:
        chosen = {}
        for j, path in enumerate(schedules[arm]):
            candidates = [evaluate(cols) for cols in path]
            front = _frontier(candidates)
            chosen[j] = _choices(front, front, None, cfg.regret_tolerance)["band"].features
        require(len(chosen) == 5, "control run count")
        bank, locks = _lock(x, y, chosen, cfg)
        masks[arm] = bank[locks["regret_constrained_medoid"]]["features"]
    return model, masks


def fit(scenario, replicate, schedules):
    """The caller supplies random schedules, never expected winners or test labels."""
    train, y, _ = draw(scenario, replicate)
    x = screen(train, y)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    rfecv = RFECV(forest(64, 42), cv=cv, step=5, min_features_to_select=5,
                  scoring="roc_auc", n_jobs=1).fit(x, y)
    model, masks = reselect(x, y, schedules)
    k = len(masks["adaptive"])
    rng = np.random.default_rng(9000 + replicate)
    indices = rng.choice(x.shape[1], k, replace=False)
    order = np.argsort(-f_classif(x,y)[0], kind="stable")
    masks.update(rfecv=list(x.columns[rfecv.support_]), random_k=list(x.columns[sorted(indices)]),
                 top_k=list(x.columns[order[:k]]))
    return dict(scenario=scenario, replicate=replicate, screen=list(x.columns),
                representatives=list(model.grouped.grouping.representatives),
                mode=model.mode, bank=list(model.bank), locks=model.locks, chosen=masks)


def recovery(mask, truth):
    selected = set(mask)
    causes = set(truth["signals"])
    correct = selected & causes
    recovered = {members[0] for members in truth["groups"] if selected.intersection(members)}
    n = len(selected)
    pairs = truth["pairs"]
    def count(hits):
        return sum(set(p).issubset(hits) for p in pairs) if pairs else np.nan
    return dict(size=n, exact_hits=len(correct), exact_recall=len(correct)/10, precision=len(correct)/n,
                group_hits=len(recovered), group_recall=len(recovered)/10,
                group_precision=len(recovered)/n, pair_hits=count(selected), group_pair_hits=count(recovered))


def evaluate(row):
    scenario, rep = row["scenario"], row["replicate"]
    x, y, truth = draw(scenario, rep)
    require(list(screen(x, y)) == row["screen"], "training screen changed")
    z, target, _ = draw(scenario, rep, test=True)
    masks = dict(row["chosen"], screen=row["screen"], oracle=truth["signals"])
    scores = []
    for name, names in masks.items():
        require(len(names) == len(set(names)) and names, "invalid mask")
        require(name == "oracle" or set(names) <= set(row["screen"]), "outside training screen")
        rf = forest(500, 51100).fit(x[names].to_numpy(), y)
        auc = roc_auc_score(target, rf.predict_proba(z[names].to_numpy())[:, 1])
        scores.append(dict(scenario=scenario, replicate=rep, method=name, auc=auc,
                           block="replay" if rep < 10 else "fresh", **recovery(names, truth)))
    return scores
