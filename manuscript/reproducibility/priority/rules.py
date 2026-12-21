"""Selection and anonymous membership for the single-exchange sensitivity study."""
from pathlib import Path
from fractions import Fraction
from collections import Counter
import csv,json
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'priority/results'
METHODS=('start','mode','priority','overlap','run')
SEEDS=range(10001,10101,5)
def read(p):return json.loads(p.read_bytes())
def select(k,c,d,s,z,sel):
    eligible=[i for i in range(5) if max(s)-s[i]<=.01]
    freq=Counter(c[i] for i in eligible)
    top=[i for i in freq if freq[i]==max(freq.values())]
    def similarity(i):
        return sum(Fraction(k-d[i][j],k+d[i][j]) for j in eligible)
    def pick(indices,fn):
        score=max(map(fn,indices))
        hits=[i for i in indices if fn(i)==score]
        if len(hits)>1:raise ValueError('A further tie requires the original mask order')
        return hits[0]
    m=pick(top,lambda i:s[i])
    j=pick(top,lambda i:(similarity(i),s[i]))
    v=pick(freq,lambda i:(similarity(i),s[i]))
    assert (m,v)==(c[sel['mode']],c[sel['run']])
    if z in top:assert similarity(z)==similarity(j)
    # Check, rather than assume, which stored arms represent J on these data.
    assert j in (m,v,z)
    src=dict(start='start',mode='mode',run='run',
             priority='start' if z in top else 'mode',
             overlap='mode' if m==j else ('run' if v==j else 'start'))
    return src,z in top and len(top)>1
def records(folder=RESULTS,tcga=True):
    if tcga:
        base=ROOT/'tcga_exchange'
        for b,u in zip(read(base/'banks.json'),read(base/'membership.json'),strict=True):
            if b['operator']!='single':continue
            z=b['start_distance']
            p=b['panel']
            start=p[z.index(0)] if 0 in z else -1
            src,tie=select(b['k'],p,b['distance'],b['scores'],start,b['selection'])
            arms={k:u['masks'][b['selection'][k]] for k in ('mode','run')}
            arms['start']=u['start']
            yield ('tcga',b['screen'],b['repeat'],b['fold'],b['first']),src,tie,arms
    else:
        with (folder/'start_code.csv').open() as f:
            codes={(int(r),int(t),int(s)):int(i) for r,t,s,i in list(csv.reader(f))[1:]}
        assert len(codes)==300
        for a in read(ROOT/'cohort/results/bank_audit.json'):
            r,f=a['repeat'],a['fold']
            for b in a['banks']:
                if b['operator']!='single':continue
                i=codes[r,f,b['first']]
                assert i==-1 or (i in b['code'] and max(b['distance'][i])<=1)
                src,tie=select(8,b['code'],b['distance'],b['dev'],i,b['indices'])
                arms=dict(b['arms'],start=a['fixed']['start'])
                for k in b['indices']:
                    assert (set(arms[k])==set(arms['start']))==(i==b['code'][b['indices'][k]])
                yield ('cv' if r<3 else 'site','f',r,f,b['first']),src,tie,arms
def plan(folder,tcga):
    source={k:s for k,s,t,a in records(folder,tcga)}
    assert len(source)==(600 if tcga else 300)
    return source
