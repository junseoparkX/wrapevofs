"""Regression and CPU smoke checks for the optional target-search modes."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from wrapevofs.config import GAConfig, PipelineConfig
from wrapevofs.pipeline import WrapEvoPipeline
from wrapevofs.selectors import genetic_rf as ga
from wrapevofs.selectors._result import SelectionResult


def _data():
    X = pd.DataFrame(np.random.default_rng(6).normal(size=(40, 6)), columns=list("abcdef"))
    return X, pd.Series([0, 1] * 20)


def _config(mode):
    return GAConfig(
        backend="cpu", population_size=4, n_runs=2, n_generations=2, cv_folds=2,
        rf_params={"n_estimators": 2}, fitness_mode="untruncated_shifted_linear",
        mutation_rate=0.5, search_mode=mode,
    )


def test_archived_ga_configuration_keeps_default_checkpoint_hash():
    config = PipelineConfig.from_dict({"ga": {"initial_off_ratio": 0.3}}).ga
    assert config.search_mode == "standard"
    # Recorded from the original v0.3.0 GAConfig before adding search_mode.
    assert ga._config_fingerprint(config) == (
        "482f4c4bab24a744a5a0c7a75d9e7343d5ecf4640ca1b1554a3b051f08974c26"
    )
    assert ga._config_fingerprint(config) != ga._config_fingerprint(
        replace(config, search_mode="target")
    )
    population = ga._initial_population(4, 100, 0.3, np.random.default_rng(91))
    assert all(mask.sum() == 70 for mask in population)


@pytest.mark.parametrize("k", [1, 3, 9])
def test_initial_population_uses_exact_k_and_changes_only_one_seed_slot(k):
    mask = np.arange(9) < k
    random = ga._initial_population(10, 9, 0.3, np.random.default_rng(1), target_k=k)
    seeded = ga._initial_population(
        10, 9, 0.3, np.random.default_rng(1), target_k=k, initial_mask=mask
    )
    assert all(child.sum() == k for child in random)
    np.testing.assert_array_equal(seeded[0], mask)
    assert not np.shares_memory(seeded[0], mask)
    np.testing.assert_array_equal(seeded[1:], random[1:])


def test_target_mutation_swaps_and_allows_both_size_directions():
    rng = np.random.default_rng(9)
    mask = np.arange(8) < 4
    np.testing.assert_array_equal(ga._mutate_target(mask, 0, rng), mask)
    children = np.asarray([ga._mutate_target(mask, 1, rng) for _ in range(64)])
    # At rate one all four pairs swap and one further edit occurs.
    assert set(children.sum(axis=1)) == {3, 5}
    assert np.all(np.sum(children != mask, axis=1) == 7)
    np.testing.assert_array_equal(mask, np.arange(8) < 4)
    assert ga._mutate_target(np.zeros(8, dtype=bool), 0, rng).sum() == 1
    assert ga._mutate_target(np.ones(1, dtype=bool), 1, rng).sum() == 1
    assert ga._mutate_target(np.ones(8, dtype=bool), 1, rng).sum() in (7, 8)


@pytest.mark.parametrize("names", [None, "ab", ["a"], ["a", "a"], ["a", "z"], ["a", 1]])
def test_seed_needs_exactly_k_distinct_column_names(names):
    with pytest.raises(ValueError, match="initial_features"):
        ga.run_genetic_rf(*_data(), 2, config=_config("target_seeded"), initial_features=names)


def test_reject_invalid_modes_rates_and_unexpected_seeds():
    with pytest.raises(ValueError, match="search_mode"):
        ga.run_genetic_rf(*_data(), 2, config=_config("unknown"))
    with pytest.raises(ValueError, match="mutation_rate"):
        ga.run_genetic_rf(*_data(), 2, config=replace(_config("target"), mutation_rate=2))
    with pytest.raises(ValueError, match="initial_features"):
        ga.run_genetic_rf(*_data(), 2, config=_config("target"), initial_features=["a", "b"])


@pytest.mark.parametrize("mode", ["target", "target_seeded"])
def test_pipeline_uses_existing_rfecv_target_in_each_run(mode, monkeypatch):
    cfg = PipelineConfig.from_dict({"ga": {"search_mode": mode}})
    cfg.ga = replace(_config(cfg.ga.search_mode), n_generations=1)
    cfg.rfecv.cv_folds = 2
    cfg.rfecv.rf_params = {"n_estimators": 2}
    cfg.rfecv.max_features_to_consider = 3
    pipeline = WrapEvoPipeline(cfg)
    X, y = _data()
    prepared = pipeline.prepare_from_frame(X.assign(label=y), "label")
    direct = {"demo": SelectionResult("demo", list(reversed(X.columns)), pd.DataFrame())}
    targets = pipeline.find_rfecv_targets(prepared, direct)
    target = targets["demo"]
    columns = direct["demo"].transform(prepared.X_train).columns
    seed = columns.isin(target.selected_features_at_target)
    original = ga._evaluate_population_detailed
    observed = []

    def capture(population, *args, **kwargs):
        observed.append(np.asarray(population))
        return original(population, *args, **kwargs)

    monkeypatch.setattr(ga, "_evaluate_population_detailed", capture)
    result = pipeline.run_ga(prepared, direct, targets)["demo"]
    assert len(observed) == cfg.ga.n_runs
    assert result.metadata["search_mode"] == mode
    for population in observed:
        assert population.shape == (cfg.ga.population_size, X.shape[1])
        assert np.all(population.sum(axis=1) == target.target_k)
        if mode == "target_seeded":
            np.testing.assert_array_equal(population[0], seed)
    expected_hash = ga._stable_mask_hash(seed) if mode == "target_seeded" else None
    assert result.metadata["initial_mask_sha256"] == expected_hash


def test_resume_checks_seed_identity_and_restores_target_mutation_rng(tmp_path, monkeypatch):
    X, y = _data()
    config = _config("target_seeded")
    expected = ga.run_genetic_rf(X, y, 2, config=config, initial_features=["a", "b"])
    live = replace(config, checkpoint_dir=str(tmp_path), progress_interval=1)
    original = ga._write_live_checkpoint

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(ga, "_write_live_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            ga.run_genetic_rf(X, y, 2, config=live, initial_features=["a", "b"])
    state = json.loads((tmp_path / "checkpoint.json").read_text(encoding="utf-8"))
    assert state["initial_mask_sha256"] == expected.metadata["initial_mask_sha256"]
    resume = replace(live, resume_from_checkpoint=True)
    with pytest.raises(ValueError, match="configuration_sha256"):
        ga.run_genetic_rf(X, y, 2, config=resume, initial_features=["a", "c"])
    with pytest.raises(ValueError, match="configuration_sha256"):
        ga.run_genetic_rf(X, y, 2, config=replace(resume, search_mode="target"))
    actual = ga.run_genetic_rf(X, y, 2, config=resume, initial_features=["b", "a"])
    pd.testing.assert_frame_equal(actual.history, expected.history)
    assert ga._solution_rows(actual.top_solutions) == ga._solution_rows(expected.top_solutions)
