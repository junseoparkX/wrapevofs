"""Rebuild Supplementary Figure S31 estimates from synthetic scores or fresh draws."""
import argparse
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.metrics import roc_auc_score
from simulation import SCENARIOS, draw, forest, recovery, require

TRAIN = range(2000, 2250)
RAW = range(2000, 2020)
PRODUCT = range(2020, 2050)
METHODS = {"pairs": ("ANOVA60", "filler", "hybrid"),
           "products": ("anova", "hybrid", "ranked", "shuffled")}


def re_pair(endpoints, rep):
    rng = np.random.default_rng([20261213, rep])
    return rng.permutation(sorted(endpoints)).reshape(15, 2).tolist()


def select(x, y, rep):
    """Use training data alone. Keep selected columns in input order."""
    ranks = np.argsort(-np.nan_to_num(f_classif(x, y)[0], nan=-np.inf), kind="stable")
    head, rest = ranks[:30], np.sort(ranks[30:])
    filler = np.random.default_rng([20261212, rep]).choice(rest, 30, replace=False)
    z = x.to_numpy()[:, rest]
    z = (z - z.mean(axis=0)) / np.maximum(z.std(axis=0), 1e-12)
    t = y.to_numpy(dtype=float)
    t = (t - t.mean()) / max(t.std(), 1e-12)
    score = np.abs(z.T @ (z * t[:, None])) / len(z)
    score[np.tril_indices(len(rest))] = -np.inf
    ranked = []
    for _ in range(15):
        i, j = np.unravel_index(score.argmax(), score.shape)
        ranked.append([rest[i], rest[j]])
        score[[i, j], :] = -np.inf
        score[:, [i, j]] = -np.inf
    hybrid = np.sort(np.r_[head, np.ravel(ranked)])
    masks = dict(ANOVA60=x.columns[np.sort(ranks[:60])].tolist(),
                 filler=x.columns[np.sort(np.r_[head, filler])].tolist(),
                 hybrid=x.columns[hybrid].tolist())
    pairings = None
    if rep in PRODUCT:
        indices = np.searchsorted(hybrid, ranked)
        pairings = dict(hybrid=masks["hybrid"], anova=masks["ANOVA60"],
                        ranked=indices.tolist(), shuffled=re_pair(indices.ravel(), rep))
    return masks, pairings


def score(scenario, rep, masks, pairings):
    x, y, truth = draw(scenario, rep)
    if rep in RAW or rep in PRODUCT:
        test, target, _ = draw(scenario, rep, test=True)

    def auc(train, holdout):
        rf = forest(200, 51100).fit(train, y)
        return roc_auc_score(target, rf.predict_proba(holdout)[:, 1])

    main = truth["signals"][:6] if truth["pairs"] else truth["signals"]
    raw = []
    for method, names in masks.items():
        values = recovery(names, truth)
        values.update(main_hits=len(set(names).intersection(main)), auc=np.nan,
                      any_pair=np.nan, any_group_pair=np.nan)
        if truth["pairs"]:
            values.update(any_pair=int(values["pair_hits"] > 0),
                          any_group_pair=int(values["group_pair_hits"] > 0))
        if rep in RAW:
            values["auc"] = auc(x[names].to_numpy(), test[names].to_numpy())
        raw.append(dict(replicate=rep, scenario=scenario, method=method, **values))

    products = []
    if rep in PRODUCT:
        names = pairings["hybrid"]
        train, holdout = x[names].to_numpy(), test[names].to_numpy()
        mu, sd = train.mean(axis=0), train.std(axis=0)
        true = {frozenset(p) for p in truth["pairs"]}

        def augment(matrix, pairs):
            z = (matrix - mu) / sd
            return np.column_stack([matrix, *(z[:, a] * z[:, b] for a, b in pairs)])

        for method in METHODS["products"]:
            exact = np.nan
            if method in ("ranked", "shuffled"):
                pairs = pairings[method]
                a, b = augment(train, pairs), augment(holdout, pairs)
                if true:
                    exact = int(any(frozenset((names[i], names[j])) in true for i, j in pairs))
            else:
                cols = pairings[method]
                a, b = x[cols].to_numpy(), test[cols].to_numpy()
            products.append(dict(scenario=scenario, replicate=rep, method=method,
                                 predictors=a.shape[1], auc=auc(a, b), exact_pair=exact))
    return raw, products


def tables(stage, scores):
    grouped = scores.groupby(["scenario", "method"])
    if stage == "pairs":
        summary = grouped.agg(n=("replicate", "size"), direct_hits=("any_pair", "sum"),
                              any_pair=("any_pair", "mean"), any_group_pair=("any_group_pair", "mean"),
                              main_hits=("main_hits", "mean"), group_hits=("group_hits", "mean"),
                              n_auc=("auc", "count"), mean_auc=("auc", "mean"))
        summary.loc[summary.any_pair.isna(), "direct_hits"] = np.nan
        measures = ("any_pair", "any_group_pair", "main_hits", "group_hits", "auc")
        treatment, controls = "hybrid", ("ANOVA60", "filler")
    else:
        summary = grouped.agg(n=("auc", "size"), mean_auc=("auc", "mean"),
                              pair_fraction=("exact_pair", "mean"))
        measures = ("auc",)
        treatment, controls = "ranked", ("shuffled", "hybrid", "anova")

    contrasts = []
    for scenario, group in scores.groupby("scenario"):
        for measure in measures:
            wide = group.pivot(index="replicate", columns="method", values=measure).dropna()
            if wide.empty:
                continue
            for ref in controls:
                delta = (wide[treatment] - wide[ref]).to_numpy()
                samples = np.random.default_rng(42).choice(delta, (5000, len(delta))).mean(axis=1)
                lower, upper = np.quantile(samples, [.025, .975])
                row = dict(scenario=scenario)
                if stage == "pairs":
                    row["measure"] = measure
                row.update(reference=ref, n=len(delta), delta=delta.mean(), lower=lower, upper=upper)
                contrasts.append(row)
    return {"summary.csv": summary.reset_index(), "paired.csv": pd.DataFrame(contrasts)}


def compare(actual, expected):
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                  rtol=0, atol=1e-12)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def check():
    mapping = pd.DataFrame(dict(train_id=TRAIN, panel_b_test_id=[r if r in RAW else np.nan for r in TRAIN],
                                panel_c_test_id=[r if r in PRODUCT else np.nan for r in TRAIN]))
    compare(mapping, read(HERE / "draws.csv"))
    keys = [(s, r) for r in TRAIN for s in SCENARIOS]
    screens = json.loads((HERE / "pairs/screens.json").read_bytes())
    pairings = json.loads((HERE / "products/pairs.json").read_bytes())
    product_keys = [(s, r) for s, r in keys if r in PRODUCT]
    for rows, expected in [(screens, keys), (pairings, product_keys)]:
        require([(row["scenario"], row["replicate"]) for row in rows] == expected, "draw order")
    masks = {k: row["masks"] for k, row in zip(keys, screens)}
    products = dict.fromkeys(keys)
    for key, row in zip(product_keys, pairings):
        p = {name: row[name] for name in METHODS["products"]}
        require(p["hybrid"] == masks[key]["hybrid"] and p["anova"] == masks[key]["ANOVA60"],
                f"product inputs changed at {key}")
        endpoints = np.ravel(p["ranked"])
        require(len(set(endpoints)) == 30 and min(endpoints) >= 0 and max(endpoints) < 60,
                f"invalid product endpoints at {key}")
        require(re_pair(endpoints, key[1]) == p["shuffled"], f"re-pairing changed at {key}")
        products[key] = p

    for stage, selected in [("pairs", keys), ("products", product_keys)]:
        scores = read(HERE / stage / "scores.csv")
        index = list(zip(scores.scenario, scores.replicate, scores.method))
        require(index == [(s, r, m) for s, r in selected for m in METHODS[stage]], "score inventory")
        ids = RAW if stage == "pairs" else PRODUCT
        require(scores.auc.notna().equals(scores.replicate.isin(ids)), "test draw map")
        for name, frame in tables(stage, scores).items():
            compare(frame, read(HERE / stage / name))
        print(f"{stage}: verified {len(scores)} score rows and both aggregate tables.")
    return masks, products


def refit(args, masks, products):
    keys = [(s, r) for s, r in masks if (not args.scenario or s == args.scenario)
            and (not args.ids or r in args.ids)]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "choose a new or empty output directory")
    locked = []
    for key in keys:
        s, r = key
        x, y, _ = draw(s, r)
        chosen, pairs = select(x, y, r)
        require(chosen == masks[key] and pairs == products[key], f"training mismatch at {key}")
        locked.append(dict(scenario=s, rep=r, masks=chosen, pairings=pairs))
    path = out / "training.json"
    path.write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
    print(f"Verified and saved {len(keys)} training selections before test scoring.", flush=True)
    rows = {"pairs": [], "products": []}
    for row in json.loads(path.read_bytes()):
        raw, augmented = score(**row)
        rows["pairs"].extend(raw)
        rows["products"].extend(augmented)
    for stage, data in rows.items():
        if not data:
            continue
        dest = out / stage
        dest.mkdir()
        scores = pd.DataFrame(data)
        reference = read(HERE / stage / "scores.csv")
        subset = set(keys)
        expected = reference[[k in subset for k in zip(reference.scenario, reference.replicate)]]
        scores.to_csv(dest / "scores.csv", index=False)
        compare(scores, expected.reset_index(drop=True))
        if len(scores) == len(reference):
            for name, frame in tables(stage, scores).items():
                frame.to_csv(dest / name, index=False)
                compare(frame, read(HERE / stage / name))
        print(f"{stage}: reproduced {len(scores)} score rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check", help="Verify the draw map and aggregate tables without fitting models")
    fit = actions.add_parser("refit", help="Regenerate training selections and score the specified draws")
    fit.add_argument("--ids", type=int, nargs="+", help="Training IDs from 2000 to 2249")
    fit.add_argument("--scenario", choices=SCENARIOS)
    fit.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    masks, products = check()
    if args.action == "refit":
        require(not args.ids or set(args.ids) <= set(TRAIN), "IDs must be in 2000–2249")
        refit(args, masks, products)
