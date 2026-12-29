"""Verify the paired TCGA exchange experiment from anonymous panel records.
Only NumPy and pandas are required. Run with assertions enabled.
"""
from pathlib import Path
import sys, json, hashlib, itertools
from fractions import Fraction
from collections import Counter
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
OPS=['single','double']
RULES=['run','mode','best','unique','start']
SCREENS=['svm_l1','xgboost','boruta_rf']
SEEDS=range(10001,10101,5)
REPEATS=[1,2]
FOLDS=range(1,6)
product=itertools.product
def digest(p):return hashlib.sha256((D/p).read_bytes()).hexdigest()
def read(p):return pd.read_csv(D/p,float_precision='round_trip')
def report(rows,name):
    df=pd.DataFrame(rows)
    if '--write' in sys.argv:df.to_csv(D/name,index=False)
    pd.testing.assert_frame_equal(df,read(name),check_dtype=False,check_exact=False,atol=1e-12,rtol=0)
    return df
def decisions():
    """Reconstruct the four choices from distances and development scores."""
    counts={o:Counter() for o in OPS}
    keys=set()
    sizes={}
    selected={}
    for b in json.loads((D/'banks.json').read_bytes()):
        op,r,f,x,s,k,p,d,ds,score,sel=[b[q] for q in 'operator repeat fold screen first k panel distance start_distance scores selection'.split()]
        assert (op,r,f,x,s) not in keys
        keys.add((op,r,f,x,s))
        ix=range(5)
        assert len(score)==len(ds)==len(p)==5 and 6<=k<=8
        assert all(0<=q<=1 for q in score)
        assert sizes.setdefault((r,f,x),k)==k
        radius=1 if op=='single' else 2
        assert all(h in (0,radius) for h in ds)
        for i,j in product(ix,repeat=2):
            assert d[i][j]==d[j][i] and abs(ds[i]-ds[j])<=d[i][j]<=min(k-4,ds[i]+ds[j])
            # In these banks different panels always have distinct scores.
            # Thus no comparison depends on a private feature-name hash.
            assert (p[i]==p[j])==(d[i][j]==0)==(score[i]==score[j])
            assert p[i]==p.index(p[i])
        legal=[i for i in ix if max(score)-score[i]<=.01]
        c=Counter(p[i] for i in legal)
        def J(i,peers):return sum(Fraction(k-d[i][j],k+d[i][j]) for j in peers)
        def T(i):return sum(k-d[i][j] for j in legal)
        def pick(fn):return max(c,key=lambda i:(fn(i),score[i]))
        a=pick(lambda i:J(i,legal))
        mode=pick(lambda i:c[i])
        best=pick(lambda i:score[i])
        unique=pick(lambda i:J(i,c))
        assert dict(run=a,mode=mode,best=best,unique=unique)==sel
        for rule in RULES:
            selected[op,rule,r,x,f,s]=0 if rule=='start' else ds[sel[rule]]
        tie=sum(v==max(c.values()) for v in c.values())>1
        jt=sum(J(i,legal)==J(a,legal) for i in c)>1
        eq=all((J(i,legal)>J(j,legal))==((T(i),c[i])>(T(j),c[j])) for i,j in product(c,repeat=2))
        if op=='single':assert eq
        counts[op].update(banks=1,one_distinct=int(len(c)==1),several_no_repeat=int(len(c)>1 and len(c)==len(legal)),
             several_repeated=int(len(c)>1 and len(c)<len(legal)),frequency_tie=int(tie),jaccard_tie=int(jt),
             differs_mode=int(a!=mode),differs_best=int(a!=best),differs_unique=int(a!=unique),
             differs_intersection=int(a!=pick(T)),differs_intersection_then_count=int(a!=pick(lambda i:(T(i),c[i]))),
             ranks_differ=int(not eq),differs_start=int(ds[a]!=0),
             differs_mode_in_tie=int(tie and a!=mode),lower_frequency=int(c[a]<c[mode]))
    assert keys==set(product(OPS,REPEATS,FOLDS,SCREENS,SEEDS))
    assert Counter(sizes.values())=={6:1,7:6,8:23}
    return report([dict(operator=o,**counts[o]) for o in OPS],'decisions.csv'),sizes,selected
def compare(sizes,selected):
    """Check the complete comparison grid and recompute paired summaries."""
    pairs=read('pairs.csv')
    assert len(pairs)==69000 and (pairs.left<pairs.right).all()
    assert (pairs.union>=pairs.intersection).all() and (pairs.intersection>=0).all()
    for q in pairs.itertuples(index=False):
        op,rule,r,x,f,s,t=q.operator,q.rule,q.repeat,q.screen,q.fixed,q.left,q.right
        if q.comparison=='seed':
            k=sizes[r,f,x]
            assert q.intersection+q.union==2*k and q.intersection>=4
            d1,d2=(selected[op,rule,r,x,f,u] for u in (s,t))
            assert abs(d1-d2)<=k-q.intersection<=d1+d2
        else:
            assert q.comparison=='fold'
            kl,kr=sizes[r,s,x],sizes[r,t,x]
            assert q.intersection+q.union==kl+kr and q.intersection<=min(kl,kr)
    pairs['R']=(pairs.union-pairs.intersection)/2
    pairs['J']=pairs.intersection/pairs.union
    pairs['E']=(pairs.intersection==pairs.union).astype(int)
    voting=read('oof.csv')
    assert len(voting)==1200 and voting.auroc.between(0,1).all()
    assert set(voting['first'])==set(SEEDS)
    scores=np.load(D/'draws.npz',allow_pickle=False)
    assert set(scores.files)=={a+'_'+r for a,r in product(OPS,RULES)}
    assert (D/'draws.npz').is_file()
    verify=json.loads((D/'validation.json').read_bytes())
    assert verify['draws']==digest('draws.npz') and verify['oof']==digest('oof.csv')
    summary=[];contrasts=[];conditions=[];A={};B={};by={}
    for a,r in product(OPS,RULES):
        k=a,r
        z=pairs[(pairs.operator==a)&(pairs.rule==r)]
        seeds=z[z.comparison=='seed']
        folds=z[z.comparison=='fold']
        for frame,fixed,idx in [(seeds,FOLDS,SEEDS),(folds,SEEDS,FOLDS)]:
            assert set(frame[['repeat','screen','fixed','left','right']].itertuples(index=False,name=None))==set(
                (rr,b,f,i,j) for rr,b,f in product(REPEATS,SCREENS,fixed) for i,j in itertools.combinations(idx,2))
        assert len(seeds)==5700 and len(folds)==1200
        assert set(seeds.R)<=set(range(3 if a=='single' else 5))
        v=voting[(voting.operator==a)&(voting.rule==r)]
        assert len(v)==120 and set(v[['repeat','screen','first']].itertuples(index=False,name=None))==set(product(REPEATS,SCREENS,SEEDS))
        score=A[k]=scores[f'{a}_{r}']
        assert score.shape==(2001,) and np.abs(score[0]-v.auroc.mean())<1e-12
        assert ((score>=0)&(score<=1)).all()
        rminus=scores[f'{a}_run']-score
        low,high=np.quantile(rminus[1:],[.025,.975])
        rec=dict(design='TCGA',operator=a,rule=r,mean_replacements=seeds.R.mean(),
                 exact=seeds.E.mean(),exact_match=seeds.E.mean(),seed_J=seeds.J.mean(),fold_J=folds.J.mean(),
                 auroc=score[0],run_minus=rminus[0],low=low,high=high,**{'n'+str(i):int((seeds.R==i).sum()) for i in range(5)})
        B[k]=rec; summary.append(rec)
        by[k]=seeds.groupby(['repeat','screen','fixed']).R.sum()
        for (rr,b,f),q in seeds.groupby(['repeat','screen','fixed']):
            conditions.append(dict(operator=a,rule=r,repeat=rr,screen=b,fold=f,mean_replacements=q.R.mean(),seed_J=q.J.mean(),exact=q.E.mean()))
    np.testing.assert_array_equal(A['single','start'],A['double','start'])
    report(conditions,'conditions.csv')
    for i,j in [((op,'run'),(op,ref)) for op in OPS for ref in RULES[1:]]+[(('double',r),('single',r)) for r in RULES]:
        delta=A[i]-A[j]
        lo,hi=np.quantile(delta[1:],[.025,.975])
        signs=by[i]-by[j]
        contrasts.append(dict(first=i[0]+'_'+i[1],second=j[0]+'_'+j[1],
             **{k:B[i][k]-B[j][k] for k in ['mean_replacements','exact','seed_J','fold_J']},
             delta_auroc=delta[0],low=lo,high=hi,fewer=int((signs<0).sum()),equal=int((signs==0).sum()),more=int((signs>0).sum())))
    return report(summary,'summary.csv'),report(contrasts,'contrasts.csv')
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run this verifier without -O.')
    ds,sizes,selected=decisions()
    sm,ct=compare(sizes,selected)
    print(ds.to_string(index=False))
    print(sm.to_string(index=False))
    print(ct.to_string(index=False))
    print('Verified 1200 anonymous banks, 69000 overlaps, 1200 pooled AUROCs and 13 paired contrasts.')

