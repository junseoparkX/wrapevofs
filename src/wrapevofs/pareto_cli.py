"""Run the v2.2 Pareto search on a prepared training partition."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from wrapevofs.pareto import ParetoConfig, run_pareto_search
from wrapevofs.consensus import ConsensusConfig, run_consensus_search


def build_parser(*, consensus: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search a prepared training CSV only. Keep validation and test rows separate.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--csv", type=Path, required=True,
                        help="UTF-8 CSV with finite numeric features and classification labels.")
    parser.add_argument("--target", required=True, help="Label column name.")
    parser.add_argument("--out", type=Path, required=True,
                        help="Output directory for pareto.json and candidates.csv.")
    parser.add_argument("--drop-columns", default="", help="Comma-separated non-feature columns.")
    if not consensus:
        parser.add_argument("--reference-file", type=Path,
                            help="Training-only comparator features, one per line or a .json array.")
    search = parser.add_argument_group("Pareto search")
    descriptions = {
        "min_size": "Smallest allowed subset.",
        "max_size": "Largest allowed subset, capped at the feature count.",
        "band_min": "Lower bound of the preferred reporting band.",
        "band_max": "Upper bound of the preferred reporting band.",
        "population_size": "Number of candidates per generation.",
        "generations": "Generations including initialization.",
        "cv_folds": "Stratified folds for development scores.",
        "n_estimators": "Trees per candidate forest.",
        "stability_repeats": "Resamples for feature selection frequencies.",
        "stability_trees": "Trees per stability forest.",
        "sample_fraction": "Fraction of training rows per resample.",
        "importance_fraction": "Fraction of top features considered per resample.",
        "regret_tolerance": "Absolute AUROC tolerance for choosing subsets.",
        "random_state": "Random seed.",
        "n_jobs": "Parallel workers per forest.",
        "core_size": "Number of highest-ranked features protected in every candidate.",
        "refit_repeats": "Number of stratified training refits for consensus.",
        "refit_trees": "Trees per refitted elimination step.",
    }
    if consensus:
        descriptions.update(band_min="Minimum subset size.", band_max="Maximum subset and refit size.")
    for name, default in asdict(ConsensusConfig() if consensus else ParetoConfig()).items():
        search.add_argument("--" + name.replace("_", "-"), type=type(default),
                            default=default, help=descriptions[name])
    return parser


def _reference(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        names = json.loads(text)
        if not isinstance(names, list) or not all(isinstance(s, str) for s in names):
            raise ValueError("--reference-file must contain a JSON array of feature names.")
        return names
    return [line.strip() for line in text.splitlines() if line.strip()]


def main(argv: list[str] | None = None, *, consensus: bool = False) -> int:
    parser = build_parser(consensus=consensus)
    args = parser.parse_args(argv)
    try:
        factory = ConsensusConfig if consensus else ParetoConfig
        config = factory(**{k: getattr(args, k) for k in asdict(factory())})
        # Check the original header before pandas renames duplicate columns.
        with args.csv.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        if not header or not all(header) or len(header) != len(set(header)):
            raise ValueError("CSV requires unique, nonempty column names.")
        if args.target not in header:
            raise ValueError(f"Missing target column: {args.target}")
        drop = [s.strip() for s in args.drop_columns.split(",") if s.strip()]
        if args.target in drop or not set(drop).issubset(header):
            raise ValueError("--drop-columns must name existing columns other than the target.")
        frame = pd.read_csv(args.csv, encoding="utf-8-sig")
        y = frame.pop(args.target)
        design = frame.drop(columns=drop)
        if consensus:
            result = run_consensus_search(design, y, config=config)
        else:
            ref = _reference(args.reference_file) if args.reference_file else None
            result = run_pareto_search(design, y, config=config, reference_features=ref)
        result.save(args.out)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Evaluated {len(result.archive)} subsets, {len(result.frontier)} on the frontier.")
    print(f"Training CV results saved to {args.out}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
