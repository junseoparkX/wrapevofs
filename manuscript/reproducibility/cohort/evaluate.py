"""Score sealed training decisions and export only aggregate results."""
from design import *
from check import key,build,verify
def test(item):
    file,folder,r,f=item
    t=json.loads((folder/f'decisions_{r}_{f}.json').read_bytes())
    x,y,c=load_part(file)
    ix,te=split(y,r,f,c)
    assert len(ix)==t['n'] and len(set(ix)&set(te))==0
    assert len(set(c[te]))==1 if r==3 else True
    x=rank(x)
    cache={}; hold={}
    for b in t['banks']:
        for rule,cols in (t['fixed']|b['arms']).items():
            panel=tuple(cols)
            if panel not in cache:
                u=x[cols].to_numpy()
                m=rf(500,51100).fit(u[ix],y.iloc[ix])
                assert list(m.classes_)==[0,1]
                cache[panel]=m.predict_proba(u[te])[:,1]
            hold[b['operator'],rule,b['first']]=cache[panel]
    print(utc(),r,f,len(cache),flush=True)
    return r,f,te,hold,t
def weight(y,rng):
    def w(v):
        n=int(np.sum(v))
        return np.vstack((np.ones(n),rng.multinomial(n,np.full(n,1./n),size=2000)))
    return w(y==1),w(y==0)
def auc(y,p,w):
    a=p[y==1][:,None]; b=p[y==0]
    pos,neg=w
    ds=((pos@((a>b)+.5*(a==b)))*neg).sum(axis=1)/(len(a)*len(b))
    assert abs(ds[0]-roc_auc_score(y,p))<1e-12
    return ds
def evaluate(file,folder,out,n):
    seal=folder/'lock.json'; spec=folder/'spec.json'
    lock=json.loads(seal.read_bytes())
    def validate():
        assert json.loads(spec.read_bytes())['inputs']==inputs(file)
        assert sha(spec)==lock['spec'] and frozen(folder)==lock['decisions'] and len(lock['decisions'])==15
    validate()
    run=dict(lock=lock,sha=sha(seal),began=utc(),inputs=inputs(file),evaluation=sha(H/'evaluate.py'))
    _,labels,c=load_part(file); y=labels.to_numpy()
    audit=[]; pred={}; groups={}; draws={}; hospitals=[]
    with ProcessPoolExecutor(n) as ex:
        for r,f,te,hold,t in ex.map(test,[(file,folder,r,f) for f in range(1,6) for r in (1,2,3)]):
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
    for op in OPS:
        for rule in RULES:
            ss=SEEDS if rule in RULES[:4] else SEEDS[:1]
            draws[key('cv',op,rule)]=np.mean([auc(y,pred[r,op,rule,s],w) for r in (1,2) for s in ss],axis=0)
            a=[]
            for f,i in groups.items():
                q=np.mean([auc(y[i],pred[3,op,rule,s][i],wc[f]) for s in ss],axis=0)
                hospitals.append([op,rule,f,len(i),int(y[i].sum()),q[0]])
                a.append(q)
            draws[key('site',op,rule)]=np.mean(a,axis=0)
    # Recode probe sets consistently across training splits. No patient-level data are exported.
    code={s:i+1 for i,s in enumerate(sorted(set().union(*(set(t['fixed']['screen']) for t in audit))))}
    for t in audit:
        for a in [t['fixed']]+[b['arms'] for b in t['banks']]:
            for k,v in a.items():a[k]=[code[i] for i in v]
    out.mkdir(exist_ok=True,parents=True)
    # Fixed decisions. Pool held-out predictions across folds within each repeat.
    # Preserve every seed set in its original order. No selection by outcome.
    rows=[]
    for first in SEEDS:
        a,b=[roc_auc_score(y,pred[i,'single','run',first]) for i in (1,2)]
        rows.append([first,first+4,a,b,(a+b)/2])
    assert abs(np.mean([x[-1] for x in rows])-draws[key('cv','single','run')][0])<1e-12
    pd.DataFrame(rows,columns='first_seed last_seed repeat_1 repeat_2 mean_auroc'.split()).to_csv(out/'single_seed_auroc.csv',index=False)
    save(out/'bank_audit.json',audit)
    np.savez_compressed(out/'draws.npz',**draws)
    pd.DataFrame(hospitals,columns='operator rule hospital n positive auroc'.split()).to_csv(out/'hospitals.csv',index=False)
    for name,table in build(audit,draws).items():
        table.to_csv(out/(name+'.csv'),index=False)
        if name in ['summary','choices','double_minus_single']: print(table.to_string(index=False))
    run['finished']=utc()
    save(out/'audit.json',run)
    verify(out)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for k in ['data','private','out']:a.add_argument('--'+k,type=Path,required=True)
    a.add_argument('--workers',type=int,default=1)
    args=a.parse_args()
    evaluate(args.data,args.private,args.out,args.workers)
