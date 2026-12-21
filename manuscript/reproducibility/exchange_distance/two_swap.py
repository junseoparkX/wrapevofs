"""Experimental fixed-core extensions of the single-swap NSGA-II operator."""
import math
from bisect import bisect_right
from collections import Counter
import numpy as np
from wrapevofs.selectors.nsga2 import _survive
from wrapevofs.selectors.swap_evolution import _uniform_order

def decode_pair(pool, rank):
    n=len(pool)
    # Numbering by the larger index. No quadratic list of pairs is required.
    j=(1+math.isqrt(1+8*rank))//2
    i=rank-j*(j-1)//2
    assert 0<=i<j<n
    return (pool[i],pool[j])

def space(d,a,r):
    return math.comb(len(d),r)*math.comb(len(a),r)

def move(d,a,r,j):
    i,k=divmod(j,math.comb(len(a),r))
    if r==1:return ((d[i],),(a[k],))
    return decode_pair(d,i),decode_pair(a,k)

def search(d,a,assess,pop,gens,seed,mode,uniform=False):
    """Fixed distance two or balanced distance one/two, relative to the grouped start."""
    if mode not in ('double','mixed') or min(len(a),len(d))<2 or pop<2 or gens<1 or pop%2:
        raise ValueError('Need a feasible double exchange and an even population')
    if set(a)&set(d) or len(set(d))!=len(d) or len(set(a))!=len(a):raise ValueError('Non-disjoint pools')
    quota=([1,2]*(pop//2)) if mode=='mixed' else [2]*pop
    if any(count*gens>space(d,a,r) for r,count in Counter(quota).items()):
        raise ValueError('Exceeds legal distinct proposals')
    first,evolve,two=np.random.SeedSequence(seed).spawn(3)
    streams={r:iter(_uniform_order(space(d,a,r),np.random.default_rng(z))) for r,z in [(1,first),(2,two)]}
    rng=np.random.default_rng(evolve)
    scores={};parents=[];priorities=[];fallback=0
    def tournament():
        u,v=rng.choice(len(parents),2,replace=False)
        return parents[u if priorities[u]<=priorities[v] else v]
    def inherit(values,pool,r):
        out=list(values)
        if len(out)>r:out.pop(int(rng.integers(len(out))))
        if len(out)<r:
            other=[x for x in pool if x not in out]
            out.append(other[int(rng.integers(len(other)))])
        for j in range(r):
            if len(pool)>r and rng.random()<.25:
                other=[x for x in pool if x not in out]
                out[j]=other[int(rng.integers(len(other)))]
        return tuple(sorted(out))
    def propose(r):
        nonlocal fallback
        if parents and not uniform:
            for _ in range(12):
                kid=inherit(tournament()[0],d,r),inherit(tournament()[1],a,r)
                if kid not in scores:return kid
            fallback+=1
        for j in streams[r]:
            kid=move(d,a,r,j)
            if kid not in scores:return kid
        raise RuntimeError('Unexpected exhaustion')
    for generation in range(gens):
        children=[]
        for r in quota:
            key=propose(r)
            assert key not in scores and len(set(key[0]))==len(set(key[1]))==r
            assert set(key[0])<=set(d) and set(key[1])<=set(a)
            cost=np.asarray(assess(key),dtype=float)
            assert cost.shape==(4,) and np.isfinite(cost).all()
            scores[key]=cost
            children.append(key)
        parents,priorities=_survive(parents+children,scores,pop,rng)
    assert len(scores)==pop*gens
    return list(scores),fallback

def test():
    from itertools import combinations, product
    for n in range(2,15):
        pool=tuple(range(n))
        assert {decode_pair(pool,j) for j in range(math.comb(n,2))}==set(combinations(pool,2))
    d,a=tuple(range(4)),tuple(range(4,24))
    for r in [1,2]:
        assert {move(d,a,r,i) for i in range(space(d,a,r))}==set(product(combinations(d,r),combinations(a,r)))
    def cost(v):return (sum(v[0]),8,-sum(v[1]),max(v[1]))
    for s in range(42,47):
        for mode in ('double','mixed'):
            for pop,gens in [(4,3),(8,5)]:
                args=(d,a,cost,pop,gens,s,mode)
                ga=search(*args);u=search(*args,uniform=True)
                assert ga==search(*args) and ga[0][:pop]==u[0][:pop] and len(set(ga[0]))==pop*gens
                assert Counter(len(t[0]) for t in ga[0])==Counter(len(t[0]) for t in u[0])
    for bad in [(d,a,cost,3,2,42,'mixed'),(d[:1],a,cost,4,2,42,'double'),
                (d,d,cost,4,2,42,'double'),(d[:2],a[:2],cost,4,2,42,'double')]:
        try:search(*bad)
        except ValueError:continue
        raise AssertionError('Expected rejection')
if __name__=='__main__':test()
