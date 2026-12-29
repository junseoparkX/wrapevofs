"""Independent decision, reproducibility and paired evaluation contracts."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from wrapevofs import ConsensusConfig, SwapConfig, run_consensus_search, run_swap_search
from wrapevofs.swap import _decision
from wrapevofs.pareto import ParetoCandidate

FAST = SwapConfig(refit_repeats=3, refit_trees=4, n_estimators=3, confirmation_trees=3,
                  generations=2, population_size=5)


@pytest.fixture(scope="module")
def data():
    x = pd.DataFrame(np.random.default_rng(19).normal(size=(45,12)), columns=list("abcdefghijkl"))
    return x,pd.Series(["red","green","blue"]*15)


@pytest.fixture(scope="module")
def result(data):
    return run_swap_search(*data,config=FAST)


def test_matches_seed_only_search(result, data):
    previous = run_consensus_search(*data,config=ConsensusConfig(
        refit_repeats=3,refit_trees=4,n_estimators=3,generations=1,population_size=4))
    assert previous.archive == result.seeds
    assert previous.choices["band"] == result.seed
    assert previous.metadata["core_features"] == list(result.core_features)
    assert all(len(s)==8 for s in result.refit_subsets)


def test_budget_and_masks(result):
    a,b=result.arms.values()
    assert a.archive[:5]==b.archive[:5]
    for name,arm in result.arms.items():
        assert len(arm.archive)==len({c.mask_hash for c in arm.archive})==10
        for c in arm.archive:
            assert c.size==result.seed.size
            assert len(set(c.features)^set(result.seed.features))==2
            assert set(result.core_features)<=set(c.features)
            assert len(c.fold_scores)==3
        eligible=[c for c in arm.archive if c.stability>=result.seed.stability-.1]
        winner=min(eligible or arm.archive,key=lambda c:(-c.score,-c.stability,c.redundancy,c.mask_hash))
        assert arm.proposal==winner
        assert len(arm.confirmation)==3
        assert result.choices[name]==(arm.proposal if arm.accepted else result.seed)


def test_exact_gain_and_strict_majority():
    seed=ParetoCandidate(("x",),.8,(.8,)*3,.65,.2,"seed")
    c=replace(seed,features=("y",),score=seed.score+.005,stability=seed.stability-.1,mask_hash="other")
    def decision(item,confirmation=(.81,.81,.81)):
        return _decision(FAST,seed,item,(.80,)*3,confirmation)
    assert decision(c)=="accepted"
    assert decision(replace(c,stability=c.stability-1e-8))=="stability_loss"
    assert decision(replace(c,score=c.score-1e-8))=="search_gain"
    assert decision(c,(.803,)*3)=="confirmation_gain"
    assert decision(c,(.9,.8,.8))=="confirmation_majority"
    assert decision(c,(.83,.82,.78))=="accepted"
    assert decision(seed)=="no_alternative"


def test_no_possible_change(data):
    x,y=data
    r=run_swap_search(x.iloc[:,:5],y,config=FAST)
    for arm in r.arms.values():
        assert not arm.archive and arm.reason=="no_alternative"
        assert not arm.accepted
    assert r.choices["swap"]==r.seed


def test_random_replay_binary_and_exports(data, result, tmp_path):
    x,y=data
    assert run_swap_search(x,y,config=FAST).to_dict()==result.to_dict()
    r=run_swap_search(x,(y=="green").astype(int),config=replace(FAST,confirmation_repeats=2))
    assert len(r.seed_confirmation)==2 and 0<=r.seed.score<=1
    r.save(tmp_path)
    assert json.loads((tmp_path/"swap.json").read_text(encoding="utf-8"))==r.to_dict()
    rows=pd.read_csv(tmp_path/"decisions.csv")
    assert list(rows["method"])==["swap","random_swap"]
    assert json.loads(rows.chosen[0])==list(r.choices["swap"].features)


@pytest.mark.parametrize("settings",[
    {"min_gain":-1},{"min_gain":np.nan},{"min_gain":True},{"max_stability_loss":2},
    {"max_stability_loss":None},{"confirmation_trees":0},{"confirmation_repeats":1},
    {"core_size":5},{"generations":0},{"n_jobs":0},
])
def test_bad_configuration(settings):
    with pytest.raises(ValueError):
        SwapConfig(**settings)


def test_reject_wrong_design(data):
    x,y=data
    with pytest.raises(TypeError):
        run_swap_search(x,y,config=ConsensusConfig())
    for features,target in [(x,y.iloc[::-1]),(x.iloc[:,:4],y),(x,y.mask(y.index==0)),
                            (x.assign(a=np.nan),y),(x.rename(columns={"a":"b"}),y)]:
        with pytest.raises(ValueError):
            run_swap_search(features,target,config=FAST)
