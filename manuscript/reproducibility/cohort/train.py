"""Fit on outer training rows alone and seal all decisions before evaluation."""
from design import *
from design import _evaluator,_mode,_choices,_frontier,_lock
def train_one(item):
    file,folder,r,f=item
    target=folder/f'decisions_{r}_{f}.json'
    if target.exists():return (r,f,'saved')
    X,y,c=load_part(file)
    ix,_=split(y,r,f,c)
    x=rank(X.iloc[ix]).reset_index(drop=True)
    label=y.iloc[ix].reset_index(drop=True)
    v=x.loc[:,x.nunique()>1]
    scores=f_classif(v,label)[0]
    x=v.iloc[:,np.sort(np.argsort(-np.nan_to_num(scores,nan=-np.inf),kind='stable')[:60])]
    assert x.shape==(len(ix),60)
    rfe=RFE(rf(64,42),n_features_to_select=8,step=5).fit(x,label)
    fixed=dict(screen=x.columns.tolist(),rfe=x.columns[rfe.support_].tolist())
    cfg=CONFIG
    g=run_group_search(x,label,config=cfg)
    fixed['start']=list(g.seed.features)
    names=g.grouping.representatives
    where={name:i for i,name in enumerate(names)}
    origin={where[name] for name in g.seed.features}
    core={where[name] for name in g.metadata['core_features']}
    drops=tuple(sorted(origin-core))
    adds=tuple(i for i in range(len(names)) if i not in origin)
    assert len(origin)==8 and len(drops)==len(core)==4 and len(adds)>=4
    assess,cache,_=_evaluator(x,label,cfg,g)
    out=[]
    for op in OPS:
        for first in SEEDS:
            masks={}
            for ii in range(5):
                seen=[g.seed]
                def value(pair):
                    remove,add=pair if op=='double' else ((pair[0],),(pair[1],))
                    cols=(origin-set(remove))|set(add)
                    assert core<=cols and len(cols)==8 and len(cols-origin)==(2 if op=='double' else 1)
                    cand=assess(cols)
                    seen.append(cand)
                    return cand.costs
                if op=='single':
                    evolve_swaps(drops,adds,value,population_size=4,generations=3,random_state=first+ii)
                else:
                    search(drops,adds,value,4,3,first+ii,'double')
                assert len(set(c.features for c in seen))==len(seen)==13
                front=_frontier(tuple(seen))
                masks[ii]=_choices(front,front,None,.01)['band'].features
            bank,locks=_lock(x,label,masks,cfg)
            panels=[tuple(b['features']) for b in bank]
            dev=[float(b['score']) for b in bank]
            elig=[i for i in range(5) if max(dev)-dev[i]<=.01]
            codes=[panels.index(p) for p in panels]
            freq=Counter(codes[i] for i in elig)
            d=[[8-len(set(a)&set(b)) for b in panels] for a in panels]
            def order(i):
                mask=np.array([a in panels[i] for a in x.columns],dtype='uint8')
                return (-dev[i],hashlib.sha256(mask.tobytes()).hexdigest())
            def pick(fn):
                return min(freq,key=lambda i:(-fn(i),order(i)))
            def j(i,el):
                return sum(Fraction(8-d[i][j],8+d[i][j]) for j in el)
            chosen=dict(run=pick(lambda i:j(i,elig)),mode=pick(lambda i:freq[i]),
                        best=pick(lambda i:dev[i]),unique=pick(lambda i:j(i,freq)))
            pkg=codes[locks['regret_constrained_medoid']]
            assert j(pkg,elig)==j(chosen['run'],elig) and dev[pkg]==dev[chosen['run']]
            chosen['run']=pkg
            out.append(dict(first=first,operator=op,indices=chosen,dev=dev,code=codes,distance=d,
                        arms={n:list(panels[i]) for n,i in chosen.items()}))
        print(utc(),r,f,op,len(cache),flush=True)
    save(target,dict(repeat=r,fold=f,n=len(ix),automatic_branch=_mode(g.seed,cfg),fixed=fixed,
                     representatives=len(names),banks=out,cache=len(cache)))
    return (r,f,len(cache),_mode(g.seed,cfg))
def train(file,folder,n):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'lock.json').exists():raise ValueError('Already locked')
    meta=folder/'spec.json'
    if not meta.exists():save(meta,dict(inputs=inputs(file),began=utc()))
    assert json.loads(meta.read_bytes())['inputs']==inputs(file)
    with ProcessPoolExecutor(n) as ex:
        for info in ex.map(train_one,[(file,folder,r,f) for f in range(1,6) for r in (1,2,3)]):
            print(utc(),info,flush=True)
    h=frozen(folder)
    assert len(h)==15
    save(folder/'lock.json',dict(utc=utc(),spec=sha(meta),decisions=h))
    print('TRAINING LOCK',sha(folder/'lock.json'),utc(),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--data',type=Path,required=True)
    a.add_argument('--private',type=Path,required=True)
    a.add_argument('--workers',type=int,default=1)
    args=a.parse_args()
    train(args.data,args.private,args.workers)

