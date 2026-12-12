import json
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from wrapevofs import ConsensusConfig, run_consensus_search, run_pareto_search, ParetoConfig
from wrapevofs.consensus_cli import main


FAST = ConsensusConfig(n_estimators=3, refit_repeats=3, refit_trees=5, population_size=8,
                       generations=2)


@pytest.fixture
def dataset():
    x = pd.DataFrame(np.random.default_rng(7).normal(size=(42,13)), columns=list("abcdefghijklm"))
    y = pd.Series(["A", "B", "C"]*14, name="outcome")
    return x, y


def test_consensus_invariants(dataset):
    r = run_consensus_search(*dataset, config=FAST)
    meta = r.metadata
    assert r.reference is None and r.choices["guarded"] is None
    assert r.choices["band"] == r.choices["stable"]
    assert r.frontier == r.band_frontier
    core = set(meta["core_features"])
    assert len(core) == 4
    assert [c.size for c in r.archive[:4]] == [5,6,7,8]
    assert len(r.archive) == len({c.mask_hash for c in r.archive}) == 16
    for i, c in enumerate(r.archive[:4], 5):
        assert set(c.features) == set(meta["consensus_features"][:i])
    for c in r.archive:
        assert core.issubset(c.features)
        assert 5 <= c.size <= 8
        assert c.score == np.mean(c.fold_scores)
        panels = [set(s) for s in meta["refit_subsets"]]
        assert c.stability == float(sum(
            Fraction(len(p.intersection(c.features)), len(p.union(c.features))) for p in panels
        ) / len(panels))
    assert all(5 <= row["min_size"] <= row["max_size"] <= 8 for row in r.history)
    threshold = max(c.score for c in r.archive) - FAST.regret_tolerance
    assert r.choices["band"].stability == max(c.stability for c in r.archive if c.score >= threshold)


def test_replay_and_save(dataset, tmp_path):
    x, y = dataset
    before = x.copy(deep=True)
    r = run_consensus_search(x, y, config=FAST)
    assert r.to_dict() == run_consensus_search(x.copy(), y.copy(), config=FAST).to_dict()
    pd.testing.assert_frame_equal(x, before)
    r.save(tmp_path)
    assert json.loads((tmp_path / "pareto.json").read_text(encoding="utf-8")) == r.to_dict()
    assert len(pd.read_csv(tmp_path / "candidates.csv")) == 16


def test_same_cv_for_identical_masks_as_original(dataset):
    x, y = dataset
    r = run_consensus_search(x,y,config=FAST)
    chosen = r.choices["band"]
    baseline = run_pareto_search(
        x, y, config=ParetoConfig(n_estimators=3, stability_repeats=2, stability_trees=3,
                                  population_size=2, generations=1),
        reference_features=chosen.features).reference
    assert baseline.mask_hash == chosen.mask_hash
    assert baseline.fold_scores == chosen.fold_scores
    assert baseline.redundancy == pytest.approx(chosen.redundancy)


def test_one_possible_mask_and_minimum(dataset):
    x,y = dataset
    r = run_consensus_search(x.iloc[:,:5], y, config=FAST)
    assert len(r.archive) == 1 and r.archive[0].size == 5
    assert r.archive[0].stability == 1.0
    with pytest.raises(ValueError, match="band_min"):
        run_consensus_search(x.iloc[:,:4], y, config=FAST)


def test_configurable_no_core_and_paired_rows(dataset):
    x,y=dataset
    cfg=replace(FAST,core_size=0,band_min=1,band_max=3)
    r=run_consensus_search(x,y,config=cfg)
    assert not r.metadata["core_features"]
    assert all(1<=c.size<=3 for c in r.archive)
    with pytest.raises(ValueError, match="index"):
        run_consensus_search(x, y.iloc[::-1], config=cfg)
    with pytest.raises(ValueError, match="labels"):
        run_consensus_search(x, y.where(y.index>1), config=cfg)


@pytest.mark.parametrize("values", [
    dict(core_size=True), dict(core_size=-1), dict(core_size=5), dict(refit_repeats=1),
    dict(refit_trees=False), dict(band_min=9), dict(n_jobs=0), dict(regret_tolerance=np.nan),
])
def test_consensus_config(values):
    with pytest.raises(ValueError):
        ConsensusConfig(**values)


def test_training_cli(dataset,tmp_path):
    x,y=dataset
    x.assign(outcome=y, person=range(len(y))).to_csv(tmp_path/"input.csv", index=False)
    args=["--csv", str(tmp_path/"input.csv"), "--out", str(tmp_path/"out"), "--target", "outcome",
          "--drop-columns", "person", "--population-size","4", "--generations","1",
          "--refit-repeats","3", "--refit-trees","3", "--n-estimators","3", "--core-size","3"]
    assert main(args)==0
    report=json.loads((tmp_path/"out/pareto.json").read_text(encoding="utf-8"))
    assert len(report["metadata"]["core_features"])==3
    assert report["metadata"]["feature_names"]==list(x)
    assert len(report["archive"])==4
    with pytest.raises(SystemExit):
        main(args+["--reference-file", "unwanted.txt"])
