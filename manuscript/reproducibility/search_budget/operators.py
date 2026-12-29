"""Instrument the two genetic operators, keeping the package survival and random fallback."""
import numpy as np
from wrapevofs.selectors.swap_evolution import _uniform_order,evolve_swaps
from wrapevofs.selectors.nsga2 import _survive

def simulate(drops,adds,cost,pop,gens,seed,arm):
    assert arm in ('ga','uniform','no_cross','no_mut')
    nd,na=len(drops),len(adds)
    n=nd*na
    init,evolution=np.random.SeedSequence(seed).spawn(2)
    rng=np.random.default_rng(evolution)
    scores={}
    stream=(j for j in _uniform_order(n,np.random.default_rng(init)) if j not in scores)
    parents,priorities=[],[]
    def winner():
        if len(parents)==1:return parents[0]
        a,b=rng.choice(len(parents),2,replace=False)
        return parents[a if priorities[a]<=priorities[b] else b]
    def mutate(v,k):
        if arm=='no_mut' or k==1 or rng.random()>=.25:return v
        j=int(rng.integers(k-1))
        return j+int(j>=v)
    def proposal():
        if parents and arm!='uniform':
            for _ in range(12):
                mom=winner()
                left=mutate(mom//na,nd)
                dad=mom if arm=='no_cross' else winner()
                right=mutate(dad%na,na)
                j=left*na+right
                if j not in scores:return j,0
            return next(stream),1
        return next(stream),0
    fallback=0
    for _ in range(gens):
        kids=[]
        for _ in range(min(pop,n-len(scores))):
            j,flag=proposal()
            assert j not in scores
            fallback+=flag
            scores[j]=np.array(cost(j))
            kids.append(j)
        if kids:parents,priorities=_survive(parents+kids,scores,pop,rng)
    assert len(scores)==min(n,pop*gens)
    if arm in ('uniform','ga'):
        # Check every proposed swap against the unmodified package.
        replay=[]
        def observe(pair):
            j=drops.index(pair[0])*na+adds.index(pair[1])
            replay.append(j)
            return cost(j)
        evolve_swaps(drops,adds,observe,population_size=pop,generations=gens,random_state=seed,uniform=arm=='uniform')
        assert replay==list(scores)
    return list(scores),fallback

def matched_paths(ga,pop,total,replicate):
    fixed={j for run in ga for j in run[:pop]}
    rem=[j for j in range(total) if j not in fixed]
    np.random.default_rng(np.random.SeedSequence([20261211,42,replicate])).shuffle(rem)
    mapping={j:j for j in fixed}
    for path in ga:
        for j in path:
            if j not in mapping:mapping[j]=rem.pop()
    assert len(set(mapping.values()))==len(mapping)
    return [[mapping[j] for j in path] for path in ga]