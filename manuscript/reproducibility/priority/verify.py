"""Rebuild counts, agreement, AUROC and paired percentile intervals, without fitting."""
from rules import *
from itertools import combinations
from statistics import mean
import numpy as np,argparse,io
def j(a,b):return len(a&b)/len(a|b)
def compute(folder):
    result=[]; diff=[]; screens=[]
    for design,n in [('tcga',600),('cv',200),('site',100)]:
        tcga=design=='tcga'
        src=plan(folder,tcga)
        which='tcga' if tcga else 'transbig'
        assert read(folder/(which+'_plan.json'))==[[*k,v] for k,v in sorted(src.items())]
        panels={};ties=0
        for key,selection,tie,arms in records(folder,tcga):
            g,b,r,f,s=key
            if g!=design:continue
            panels[b,r,f,s]={k:set(arms[v]) for k,v in selection.items()}
            ties+=tie
        assert len(panels)==n
        with np.load(folder/(design+'.npz')) as z:auc=dict(z)
        assert set(auc)==set(METHODS) and all(v.shape==(2001,) and np.all((v>=0)&(v<=1)) for v in auc.values())
        ref='tcga_exchange' if tcga else 'cohort/results'
        with np.load(ROOT/ref/'draws.npz') as z:
            for k in ['start','mode','run']:
                np.testing.assert_allclose(auc[k],z[('' if tcga else design+'_')+'single_'+k],rtol=0,atol=1e-12)
        for k in METHODS:
            seed=[];fold=[];totals=Counter()
            for (b,r,f,s),row in panels.items():
                u=row[k]
                for a in SEEDS:
                    if a>=s:continue
                    v=panels[b,r,f,a][k]
                    assert len(u)==len(v)
                    seed.append((len(u-v),j(u,v)))
                    totals[b]+=len(u-v)
                for i in range(1,f):fold.append(j(u,panels[b,r,i,s][k]))
            assert len(seed)==n*19//2 and len(fold)==n*2
            result.append([design,k,n,ties,sum(t[k]==t['start'] for t in panels.values()),
                           sum(t[k]!=t['run'] for t in panels.values()),len(seed),sum(totals.values()),
                           mean(t[0] for t in seed),mean(t[1] for t in seed),mean(fold),auc[k][0]])
            screens.extend([design,b,k,x] for b,x in sorted(totals.items()))
        for a,b in combinations(METHODS[::-1],2):
            delta=auc[a]-auc[b]
            diff.append([design,a,b,delta[0],*np.quantile(delta[1:],[.025,.975])])
    return {'summary':['design rule banks start_tied_mode retained differing_vs_run pairs total mean seed_J fold_J AUROC',result],
            'contrasts':['design left right difference lower upper',diff],
            'counts':['design screen rule replacements',screens]}
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--folder',type=Path,default=RESULTS)
    a.add_argument('--write',action='store_true')
    args=a.parse_args()
    assert __debug__
    for name,(header,data) in compute(args.folder).items():
        target=args.folder/(name+'.csv')
        buf=io.StringIO()
        csv.writer(buf,lineterminator='\n').writerows([header.split()]+data)
        if args.write:target.write_text(buf.getvalue())
        with target.open() as f:
            for a,b in zip(csv.reader(f),csv.reader(io.StringIO(buf.getvalue())),strict=True):
                for x,y in zip(a,b,strict=True):
                    assert x==y or abs(float(x)-float(y))<1e-12
        print(name,len(data),'rows verified')
