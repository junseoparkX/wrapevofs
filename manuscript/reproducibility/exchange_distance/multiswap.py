"""Standalone research extension for the WrapEvoFS 0.4.0 grouped exchange policy.

Pass a training-fold DataFrame after screening and its aligned response.
Never pass held-out examples. This module does not modify installed package defaults.
"""
from dataclasses import replace
from wrapevofs.adaptive import AdaptiveConfig, _evaluator, _lock, _mode
from wrapevofs.group_search import run_group_search
from wrapevofs.pareto import _frontier, _choices
from two_swap import search, space

def run_multiswap(X,y,*,mode='double',population_size=4,generations=3,uniform=False,config=None):
    """Evaluate audited distance-two or 50:50 mixed proposals with 5 starts and a common lock.

    This experiment is scoped to folds assigned to the exchange mode.
    The starting set remains eligible at all times. X and y must be aligned pandas objects.
    """
    cfg=replace(config or AdaptiveConfig(),population_size=population_size,generations=generations)
    if not X.index.equals(y.index):raise ValueError('Training data and labels must be row aligned')
    if mode not in ('double','mixed') or population_size%2:raise ValueError('Use double or mixed with an even population')
    g=run_group_search(X,y,config=cfg)
    if _mode(g.seed,cfg)!='exchange':raise ValueError('The fitted policy did not select exchange for this partition')
    names=g.grouping.representatives
    where={name:i for i,name in enumerate(names)}
    origin={where[name] for name in g.seed.features}
    core={where[name] for name in g.metadata['core_features']}
    drops=tuple(sorted(origin-core))
    adds=tuple(i for i in range(len(names)) if i not in origin)
    if not core<=origin or min(len(drops),len(adds))<2:raise ValueError('Not enough free features for two exchanges')
    evaluate,cache,_=_evaluator(X,y,cfg,g)
    masks={};traces=[]
    for i in range(5):
        seen=[g.seed]
        def cost(pair):
            rm,add=pair
            cols=origin.difference(rm).union(add)
            if len(cols)!=len(origin) or not core<=cols:raise RuntimeError('Core or size invariant failed')
            result=evaluate(cols)
            seen.append(result)
            return result.costs
        run_seed=(cfg.random_state+i)%2**32
        visited,fallback=search(drops,adds,cost,population_size,generations,run_seed,mode,uniform)
        front=_frontier(tuple(seen))
        best=_choices(front,front,None,cfg.regret_tolerance)['band']
        masks[i]=best.features
        traces.append(dict(seed=run_seed,visits=visited,fallback=fallback,winner=best.features))
    bank,locks=_lock(X,y,masks,cfg)
    chosen=locks['regret_constrained_medoid']
    selected=bank[chosen]['features']
    return dict(mode=mode,uniform=uniform,starting_features=list(g.seed.features),
        selected_features=list(selected),core_features=list(g.metadata['core_features']),
        changed=len(set(selected)-set(g.seed.features)),representatives=list(names),bank=bank,
        selected_run=chosen,traces=traces,double_space=space(drops,adds,2),
        single_space=space(drops,adds,1),distinct_proposals=len(cache)-len(g.seeds))
