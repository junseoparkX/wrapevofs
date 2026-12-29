"""Exercise the v2.2 adaptive selector on independent synthetic training rows."""

import numpy as np
import pandas as pd

from wrapevofs import AdaptiveConfig, run_adaptive_search


def main() -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(80, 12)), columns=[f"x{i}" for i in range(12)])
    X["proxy"] = -X["x0"]
    y = pd.Series((X["x0"] + X["x1"] + rng.normal(size=len(X)) > 0).astype(int))
    # Small budgets for a quick example. Use AdaptiveConfig() for research defaults.
    cfg = AdaptiveConfig(refit_repeats=3, refit_trees=4, n_estimators=4,
                         locking_trees=8, generations=2)
    result = run_adaptive_search(X, y, config=cfg)
    panels = [tuple(run["features"]) for run in result.bank]
    assert result.selected_features in panels
    assert not {"x0", "proxy"}.issubset(result.selected_features)
    print("Mode", result.mode)
    print("Selected features", result.selected_features)
    print("Distinct panels", len(set(panels)))


if __name__ == "__main__":
    main()
