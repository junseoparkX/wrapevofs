"""Integration checks for development-only stable-core feature selection."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from wrapevofs.config import PipelineConfig
from wrapevofs.pipeline import WrapEvoPipeline
from wrapevofs.selectors import genetic_rf as ga


def _data():
    rng = np.random.default_rng(132)
    X = pd.DataFrame(rng.normal(size=(64, 8)), columns=list("abcdefgh"))
    y = pd.Series([0, 1] * 32)
    X["a"] += 1.25 * y
    return X, y


def _pipeline_config():
    return PipelineConfig.from_dict({
        "split": {"stratify": False, "random_state": 72},
        "first_stage": {
            "enabled_methods": ["svm_l1"],
            "svm_l1": {"c_grid": [1.0], "cv_folds": 2, "n_jobs": 1},
        },
        "rfecv": {
            "cv_folds": 2, "rf_params": {"n_estimators": 2},
            "method_max_features_to_consider": {"svm_l1": 4},
        },
        "ga": {
            "search_mode": "stable_core", "fitness_mode": "untruncated_shifted_linear",
            "backend": "cpu", "n_runs": 2, "population_size": 4, "n_generations": 3,
            "cv_folds": 2, "mutation_rate": 1.0, "crossover_rate": 1.0,
            "rf_params": {"n_estimators": 2},
            "stability_trees": 3, "stability_repeats": 4,
            "stability_weight": 0.19, "stability_min_frequency": 0.5,
        },
        "locking": {"enabled": True, "strategy": "regret_constrained_medoid", "cv_folds": 2},
        "scoring": {"unified_metric": "macro_ovr_auroc"},
    })


def _same_search(left, right):
    pd.testing.assert_frame_equal(left.history, right.history, check_exact=True)
    assert ga._solution_rows(left.top_solutions) == ga._solution_rows(right.top_solutions)
    for key in ("stability", "expected_dice_by_run", "configuration_sha256"):
        assert left.metadata[key] == right.metadata[key]


def test_stable_core_all_generations_and_three_objective_terms(monkeypatch):
    X, y = _data()
    cfg = _pipeline_config().ga
    k = 4
    observed = []
    original = ga._evaluate_population_detailed

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        observed.append(result)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(ga, "_evaluate_population_detailed", capture)
        result = ga.run_genetic_rf(X, y, k, config=cfg)
    _same_search(result, ga.run_genetic_rf(X, y, k, config=cfg))
    assert len(observed) == cfg.n_runs * cfg.n_generations
    assert result.metadata["stability_weight"] == cfg.stability_weight
    profile = result.metadata["stability"]
    core = X.columns.isin(profile["core_features"])
    assert core.sum() == 2
    freq = np.array([profile["selection_counts"][name] for name in X]) / cfg.stability_repeats
    for evaluation, row in zip(observed, result.history.itertuples(), strict=True):
        masks = np.stack(evaluation.population)
        sizes = masks.sum(axis=1)
        assert masks[:, core].all()
        assert np.all((1 <= sizes) & (sizes <= k))
        if row.generation == 0:
            assert np.all(sizes == k)
        dice = 2 * (masks @ freq) / (k + sizes)
        size_cost = cfg.size_penalty_lambda * sizes / k
        instability = cfg.stability_weight * (1 - dice)
        objective = evaluation.base_scores - size_cost - instability
        np.testing.assert_allclose(evaluation.raw_objectives, objective, atol=1e-14)
        np.testing.assert_allclose(evaluation.ranking_scores, objective, atol=1e-14)
        assert row.expected_dice == pytest.approx(dice[0])
        assert row.size_cost == pytest.approx(size_cost[0])
        assert row.instability_cost == pytest.approx(instability[0])
        assert row.best_score == pytest.approx(objective.max())
        assert row.core_count == core.sum()
    for solution in result.top_solutions:
        assert solution.mask[core].all()
        dice = 2 * freq[solution.mask].sum() / (k + solution.n_features)
        assert result.metadata["expected_dice_by_run"][str(solution.run_id)] == pytest.approx(dice)
        assert solution.score == pytest.approx(
            solution.base_score - cfg.size_penalty_lambda * solution.n_features / k
            - cfg.stability_weight * (1 - dice)
        )


@pytest.mark.parametrize("k,core_fraction", [(1, 0.5), (3, 0.)])
def test_empty_core_is_valid_for_small_targets_and_opt_out(k, core_fraction):
    cfg = replace(_pipeline_config().ga, stability_core_fraction=core_fraction, n_runs=1)
    result = ga.run_genetic_rf(*_data(), k, config=cfg)
    assert result.metadata["stability"]["core_features"] == []
    assert (result.history.core_count == 0).all()
    assert result.history.feature_count.between(1, k).all()


def test_stable_core_rejects_ambiguous_names_and_infeasible_folds():
    X, y = _data()
    cfg = _pipeline_config().ga
    with pytest.raises(ValueError, match="named columns"):
        ga.run_genetic_rf(pd.DataFrame(X.to_numpy()), y, 3, config=cfg)
    y[:] = 0
    y.iloc[-1] = 1
    with pytest.raises(ValueError, match="cv_folds"):
        ga.run_genetic_rf(X, y, 3, config=cfg)


@pytest.mark.parametrize("overrides", [
    {"stability_weight": -0.01}, {"stability_weight": np.nan},
    {"size_penalty_lambda": np.inf}, {"fitness_mode": "legacy_zero_truncated_linear"},
])
def test_stable_core_rejects_invalid_objective(overrides):
    with pytest.raises(ValueError, match="stable_core"):
        ga.run_genetic_rf(*_data(), 4, config=replace(_pipeline_config().ga, **overrides))


def test_config_pipeline_ignores_both_test_columns_and_outcomes():
    X, y = _data()
    frame = X.assign(label=y)
    config = _pipeline_config()
    config.ga.n_generations = 2
    first = WrapEvoPipeline(config).run_full(frame, target_column="label")
    # An unstratified split keeps the row partition fixed when test labels change.
    held_out = first.prepared.split.test_index
    frame.loc[held_out, X.columns] = -1000.
    frame.loc[held_out, "label"] = 1 - y.loc[held_out]
    second = WrapEvoPipeline(config).run_full(frame, target_column="label")
    pd.testing.assert_index_equal(held_out, second.prepared.split.test_index)
    assert not first.prepared.X_test.equals(second.prepared.X_test)
    assert not first.prepared.y_test.equals(second.prepared.y_test)
    a, b = first.ga_results["svm_l1"], second.ga_results["svm_l1"]
    assert a.metadata["search_mode"] == "stable_core"
    _same_search(a, b)
    left, right = first.locking_results["svm_l1"], second.locking_results["svm_l1"]
    assert left.selected_features == right.selected_features
    assert set(a.metadata["stability"]["core_features"]) <= set(left.selected_features)
    assert left.metadata["selected_within_declared_tolerance"]
    assert {json.loads(record)["run_seed"] for record in left.candidate_audit["seeds"]} == {
        config.locking.random_state
    }
    pd.testing.assert_frame_equal(left.candidate_audit, right.candidate_audit)


def test_stable_core_resume_exact_and_rejects_modified_settings(tmp_path, monkeypatch):
    X, y = _data()
    cfg = _pipeline_config().ga
    expected = ga.run_genetic_rf(X, y, 4, config=cfg)
    live = replace(cfg, checkpoint_dir=str(tmp_path), progress_interval=1)
    original = ga._write_live_checkpoint

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(ga, "_write_live_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            ga.run_genetic_rf(X, y, 4, config=live)
    resume = replace(live, resume_from_checkpoint=True)
    for change in (
        {"stability_weight": 0.11}, {"stability_repeats": 5}, {"stability_trees": 4},
        {"stability_min_frequency": 0.25}, {"stability_sample_fraction": 0.6},
        {"stability_core_fraction": 0.25}, {"search_mode": "target"},
    ):
        with pytest.raises(ValueError, match="configuration_sha256"):
            ga.run_genetic_rf(X, y, 4, config=replace(resume, **change))
    actual = ga.run_genetic_rf(X, y, 4, config=resume)
    _same_search(actual, expected)
