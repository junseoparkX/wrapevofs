"""TRANSBIG single-exchange replay with a frozen plan, matched to evaluate.py."""
from rules import ROOT,plan,METHODS,read
import sys
sys.path.insert(0,str(ROOT/'cohort'))
from design import *
from evaluate import weight,auc
from check import key
def test(item):
    file,folder,r,f,src=item
    t=json.loads((folder/f'decisions_{r}_{f}.json').read_bytes())
    x,y,c=load_part(file)
    ix,te=split(y,r,f,c)
    assert len(ix)==t['n'] and len(set(ix)&set(te))==0
    assert len(set(c[te]))==1 if r==3 else True
    x=rank(x)
    cache={}; hold={}
    for b in t['banks']:
        if b['operator']!='single':continue
        for rule,arm in src['cv' if r<3 else 'site','f',r,f,b['first']].items():
            cols=(t['fixed']|b['arms'])[arm]
            panel=tuple(cols)
            if panel not in cache:
                u=x[cols].to_numpy()
                m=rf(500,51100).fit(u[ix],y.iloc[ix])
                assert list(m.classes_)==[0,1]
                cache[panel]=m.predict_proba(u[te])[:,1]
            hold[b['operator'],rule,b['first']]=cache[panel]
    print(utc(),r,f,len(cache),flush=True)
    return r,f,te,hold,t
def evaluate(file,folder,out,n):
    seal=folder/'lock.json'; spec=folder/'spec.json'
    lock=json.loads(seal.read_bytes())
    def validate():
        assert json.loads(spec.read_bytes())['inputs']['data']==sha(file)
        assert sha(spec)==lock['spec'] and frozen(folder)==lock['decisions'] and len(lock['decisions'])==15
    validate()
    src=plan(out,False)
    with (out/'transbig_plan.json').open('x') as h:json.dump([[*k,v] for k,v in sorted(src.items())],h)
    print('Sealed 300 banks. Starting paired evaluation.',flush=True)
    _,labels,c=load_part(file); y=labels.to_numpy()
    audit=[]; pred={}; groups={}; draws={}; hospitals=[]
    with ProcessPoolExecutor(n) as ex:
        for r,f,te,hold,t in ex.map(test,[(file,folder,r,f,src) for f in range(1,6) for r in (1,2,3)]):
            audit.append(t)
            if r==3:groups[f]=te
            for k,a in hold.items():
                p=pred.setdefault((r,*k),np.full(len(y),np.nan))
                assert np.isnan(p[te]).all()
                p[te]=a
    validate()
    assert all(np.isfinite(v).all() for v in pred.values())
    rng=np.random.default_rng(P['bootstrap_seed'])
    w=weight(y,rng)
    wc={f:weight(y[i],rng) for f,i in groups.items()}
    for op in ['single']:
        for rule in METHODS:
            ss=SEEDS
            draws[key('cv',op,rule)]=np.mean([auc(y,pred[r,op,rule,s],w) for r in (1,2) for s in ss],axis=0)
            a=[]
            for f,i in groups.items():
                q=np.mean([auc(y[i],pred[3,op,rule,s][i],wc[f]) for s in ss],axis=0)
                hospitals.append([op,rule,f,len(i),int(y[i].sum()),q[0]])
                a.append(q)
            draws[key('site',op,rule)]=np.mean(a,axis=0)
    with np.load(H/'results/draws.npz') as ref:
        for design in ('cv','site'):
            for k in ('mode','run','start'):
                v=key(design,'single',k)
                np.testing.assert_allclose(draws[v],ref[v],atol=1e-12,rtol=0)
            np.savez_compressed(out/(design+'.npz'),**{k:draws[key(design,'single',k)] for k in METHODS})
    print({k:float(v[0]) for k,v in draws.items()})
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for k in ['data','private','out']:a.add_argument('--'+k,type=Path,required=True)
    a.add_argument('--workers',type=int,default=1)
    args=a.parse_args()
    evaluate(args.data,args.private,args.out,args.workers)

