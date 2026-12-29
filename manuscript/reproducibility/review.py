"""Offline entry point for the artificial-data review supplement."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT/"frozen"
sys.path.insert(0, str(ROOT))
from simulation import SCENARIOS, evaluate, fit, require
from sensitivity import records, thresholds, verify_bank
import numpy as np
import pandas as pd


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    manifest = read(ROOT/"SHA256.json")
    for name, expected in manifest.items():
        require(digest(ROOT/name) == expected, f"checksum mismatch for {name}")
    rows = read(FROZEN/"decisions.json")
    keys = [(r["scenario"],r["replicate"]) for r in rows]
    require(keys == [(s,i) for i in range(5,20) for s in SCENARIOS], "bank inventory")
    for row in rows:
        verify_bank(row)
    print(f"Verified {len(manifest)} files, {len(rows)} synthetic banks and {4*len(rows)} locks.", flush=True)
    return rows


def csv(name):
    return pd.read_csv(FROZEN/name, float_precision="round_trip")


def compare(frame, reference, keys):
    require(set(frame.columns) == set(reference.columns), "column drift")
    a = frame.set_index(keys).sort_index()
    b = reference.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(a[b.columns], b, check_dtype=False, check_exact=False,
                                  rtol=0, atol=1e-12)


def contrasts(scores):
    for block, part in scores.groupby("block"):
        for metric in ("auc", "size", "group_hits", "exact_hits", "precision", "group_precision"):
            matrix = part.pivot(index=["replicate", "scenario"], columns="method", values=metric)
            for control in ("group_seed", "matched_0", "matched_1", "matched_2", "rfecv", "top_k", "random_k"):
                paired = (matrix.adaptive - matrix[control]).groupby("replicate").mean().to_numpy()
                rng = np.random.default_rng(42)
                sample = rng.choice(paired, size=(5000, paired.size)).mean(axis=1)
                lo, hi = np.quantile(sample, [.025, .975])
                yield dict(block=block, metric=metric, comparator=control,
                           replicate_blocks=len(paired), delta=paired.mean(), lo=lo, hi=hi)


def summary():
    df = csv("scores.csv")
    require(len(df) == 600 and (df.block == "fresh").sum() == 400, "score inventory")
    for names, file in [(["block", "method"], "summary.csv"),
                        (["block", "scenario", "method"], "scenario_summary.csv")]:
        frame = df.drop(columns="replicate").groupby(names).mean(numeric_only=True).reset_index()
        compare(frame, csv(file), names)
    table = pd.DataFrame(contrasts(df))
    compare(table, csv("contrasts.csv"), ["block", "metric", "comparator"])
    print("Reproduced two summary tables and all 84 paired contrasts.", flush=True)


def run_fits(rows, out, refit):
    frozen = []
    for i, row in enumerate(rows, 1):
        sc, rep = row["scenario"], row["replicate"]
        if refit:
            observed = fit(sc, rep, row["schedules"])
            for field in ("chosen", "locks", "mode", "screen", "representatives"):
                require(observed[field] == row[field], f"training mismatch: {sc}, {rep}, {field}")
            for a, b in zip(observed["bank"], row["bank"], strict=True):
                require(a["features"] == b["features"], "run candidate drift")
                np.testing.assert_allclose(a["folds"], b["folds"], rtol=0, atol=1e-12)
        else:
            observed = row
        frozen.append({name:observed[name] for name in ("scenario", "replicate", "screen", "chosen")})
        print(f"Training masks verified {i}/{len(rows)}: {sc} {rep}", flush=True)
    path = out/"locked_masks.json"
    path.write_text(json.dumps(frozen, indent=1)+"\n", encoding="utf-8")
    h = digest(path)
    (out/"locked_masks.sha256").write_text(h+"\n", encoding="ascii")
    scores = []
    for i, row in enumerate(read(path), 1):
        scores.extend(evaluate(row))
        print(f"Scored {i}/{len(rows)} test samples of 600 observations", flush=True)
    require(digest(path) == h, "changed masks after locking")
    frame = pd.DataFrame(scores)
    frame.to_csv(out/"scores.csv", index=False)
    expected = csv("scores.csv")
    keys = {(r["scenario"],r["replicate"]) for r in rows}
    subset = expected[[k in keys for k in zip(expected.scenario, expected.replicate)]]
    compare(frame, subset, ["scenario", "replicate", "method", "block"])
    print(f"All {len(frame)} endpoint rows reproduced.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check", "test", "smoke", "audit", "refit", "rescore"])
    p.add_argument("--out", type=Path, help="New or empty output directory")
    p.add_argument("--block", choices=["replay", "fresh", "all"], default="all")
    p.add_argument("--ids", type=int, nargs="+", choices=range(5, 20))
    p.add_argument("--scenario", choices=SCENARIOS)
    args = p.parse_args()
    all_rows = verify()
    summary()
    if args.action == "check":
        return
    if args.action == "test":
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT/"software/src"), *filter(None, [os.getenv("PYTHONPATH")])]), PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "test_review.py", "software/tests"], cwd=ROOT, env=env, check=True)
        return
    ids = {"replay":range(5,10), "fresh":range(10,20), "all":range(5,20)}[args.block]
    if args.ids:
        require(set(args.ids).issubset(ids), "ID outside requested block")
        ids = args.ids
    rows = [r for r in all_rows if r["replicate"] in ids and
            (not args.scenario or r["scenario"] == args.scenario)]
    if args.action == "smoke":
        require(args.block == "all" and not args.ids and not args.scenario,
                "use refit to choose other simulations")
        rows = [r for r in all_rows if r["scenario"] == "additive" and r["replicate"] == 10]
    out = args.out or Path("review_"+args.action)
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), f"choose a new or empty --out directory: {out}")
    if args.action == "audit":
        table = pd.DataFrame(x for r in rows for x in records(r))
        table.to_csv(out/"radius.csv", index=False)
        pd.DataFrame(x for r in rows for x in thresholds(r)).to_csv(out/"thresholds.csv", index=False)
        print(f"Audited {len(rows)} banks; {int((table.same_as_package == False).sum())} "
              "differences between rational and package medoids.")
    else:
        run_fits(rows, out, args.action != "rescore")


if __name__ == "__main__":
    main()
