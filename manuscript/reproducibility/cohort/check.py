"""Aggregate-only reconstruction. python -B check.py [results]"""
from itertools import combinations
from fractions import Fraction
from collections import Counter
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
OPS=['single','double']
RULES=['run','mode','best','unique','start','rfe','screen']
SETS={'cv':[1,2],'site':[3]}
def key(design,operator,rule):return f'{design}_{operator}_{rule}'
def mean(x):return float(np.mean(x))
def interval(x):
    lo,hi=np.quantile(x[1:],[.025,.975])
    return (x[0],lo,hi)
def score(x):
    n=len(x)
    return len(x[0]-x[1]),len(x[0]&x[1])/len(x[0]|x[1])
def vote(b):
    d=b['distance']; dev=b['dev']; c=b['code']
    e=[i for i in range(5) if max(dev)-dev[i]<=.01]
    a=Counter(c[i] for i in e)
    def s(i,indices):return sum(Fraction(8-d[i][j],8+d[i][j]) for j in indices)
    def winners(fn):
        h=max(map(fn,a))
        z=[i for i in a if fn(i)==h]
        return z,[i for i in z if dev[i]==max(dev[j] for j in z)]
    for rule,fx in zip(RULES[:4],[lambda i:s(i,e),a.get,lambda i:dev[i],lambda i:s(i,a)]):
        assert b['indices'][rule] in winners(fx)[1]
    mo=winners(a.get)[0]
    j=winners(lambda i:s(i,e))[0]
    m=b['indices']
    return (int(len(mo)>1),int(len(j)>1),int(m['run']!=m['mode']),int(a[m['run']]<max(a.values())),
            int(m['run']!=m['best']),int(m['run']!=m['unique']))
def build(files,draws):
    panels={}; summary=[]; comparisons=[]; choice=[]; folds=[]; contrasts=[]
    for t in files:
        for b in t['banks']:
            for arm,panel in (t['fixed']|b['arms']).items():
                panels[t['repeat'],t['fold'],b['operator'],arm,b['first']]=set(panel)
                assert len(set(panel))==(60 if arm=='screen' else 8)
    for design,rs in SETS.items():
        for op in OPS:
            vs=[vote(b) for t in files if t['repeat'] in rs for b in t['banks'] if b['operator']==op]
            assert len(vs)==100*len(rs)
            choice.append([design,op,len(vs),*np.sum(vs,axis=0)])
            run=draws[key(design,op,'run')]
            for rule in RULES:
                d=[]; jj=[]; fj=[]
                for r in rs:
                    def p(f,s):return panels[r,f,op,rule,s]
                    for f in range(1,6):
                        x,j=zip(*(score((p(f,a),p(f,b))) for a,b in combinations(range(10001,10101,5),2)))
                        folds.append([design,op,rule,r,f,mean(x),mean(j)])
                        d.extend(x); jj.extend(j)
                    fj.extend(score((p(f,s),p(g,s)))[1] for f,g in combinations(range(1,6),2) for s in range(10001,10101,5))
                assert len(d)==len(rs)*950 and max(d)<=(2 if op=='single' else 4)
                if rule=='run':base=np.asarray(d)
                u=draws[key(design,op,rule)]
                assert len(u)==2001 and np.all((u>=0)&(u<=1))
                summary.append([design,op,rule,mean(d),d.count(0)/len(d),mean(jj),mean(fj),u[0],*interval(run-u)])
                z=base-d
                delta=z.reshape(-1,190).sum(axis=1)
                comparisons.append([design,op,rule,*[d.count(k) for k in range(5)],mean(z),
                                     *(int(a.sum()) for a in [z<0,z==0,z>0,delta<0,delta==0,delta>0])])
                if op=='double':
                    x=next(t for t in summary if t[:3]==[design,'single',rule])
                    contrasts.append([design,rule,mean(d)-x[3],mean(jj)-x[5],mean(fj)-x[6],
                                      *interval(u-draws[key(design,'single',rule)])])
    return {name:pd.DataFrame(a,columns=columns.split()) for name,a,columns in [
        ('summary',summary,'design operator rule mean_replacements exact seed_J fold_J auroc run_minus low high'),
        ('pairs',comparisons,'design operator rule zero one two three four run_minus run_fewer same run_more splits_fewer splits_same splits_more'),
        ('choices',choice,'design operator banks freq_ties jaccard_ties vs_mode lower_frequency vs_best vs_unique'),
        ('splits',folds,'design operator rule repeat fold mean_replacements seed_J'),
        ('double_minus_single',contrasts,'design rule replacements seed_J fold_J auroc low high')]}
def verify(root):
    files=json.loads((root/'bank_audit.json').read_bytes())
    with np.load(root/'draws.npz',allow_pickle=False) as draws:
        for name,table in build(files,draws).items():
            pd.testing.assert_frame_equal(table,pd.read_csv(root/(name+'.csv')),atol=1e-11,rtol=1e-11,check_dtype=False)
        hospitals=pd.read_csv(root/'hospitals.csv')
        for (op,rule),a in hospitals.groupby(['operator','rule']):
            assert len(a)==5 and abs(a.auroc.mean()-draws[key('site',op,rule)][0])<1e-12
    print('PASS: decisions, replacement distributions, agreement and paired intervals')
if __name__=='__main__':verify(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))

