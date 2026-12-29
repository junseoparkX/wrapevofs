"""Evaluate locked choices. Only condition-averaged AUROCs and anonymous panel counts are exported."""
from train_exchange import *
import evaluate_caps as ev
import zipfile
from itertools import product
def pool_block(q):
    screen,r,predictions=q
    assert len(predictions)==5
    ids=np.concatenate([t[2] for t in predictions]); order=np.argsort(ids)
    assert np.array_equal(ids[order],np.arange(491))
    y=np.concatenate([t[3] for t in predictions])[order]
    w=ev.weights(y);cache={};scores={}
    for op,rule,s in product(('double','single'),RULES,FIRST):
        prob=np.concatenate([t[4][op,rule,s] for t in predictions])[order]
        h=prob.tobytes()
        if h not in cache:cache[h]=ev.auc(y,prob,w)
        scores[op,rule,s]=cache[h]
    with np.load('two/scores.npz') as ref:
        for op,m in [('single','4x3_ga'),('double','4x3_double_ga')]:
            np.testing.assert_allclose(scores[op,'run',42],ref[f'{screen}__{r}__100__{m}'],rtol=0,atol=1e-12)
    return y,scores,len(cache)
def verify():
    assert provenance()==read(HERE/'protocol.json')
    lock=read(HERE/'decision_lock.json')
    assert sha(HERE/'protocol.json')==lock['inputs']
    check(P,lock['files'])
    assert len(lock['files'])==30
    assert sha('test.zip')==read('evaluation_lock.json')['inputs']['test.zip']
    with zipfile.ZipFile('test.zip') as z:
        check('test',json.loads(z.read('test/tests.json')))
    assert sha('two/scores.npz')==read('two/verify.json')['aggregate']
    return dict(code=sha(__file__),lock=sha(HERE/'decision_lock.json'),evaluator=sha('evaluate_caps.py'),ref=sha('two/scores.npz'),test=sha('test.zip'))
def main():
    m=verify()
    freeze(HERE/'evaluation_inputs.json',m)
    work=[]
    for i in range(30):
        d=read(record(i))
        assert tuple(d['key'])==keys[i]
        arms={(op,t,row['first']):row[label][t] for row in d['rows'] for t in RULES for op,label in [('single','single'),('double','selection')]}
        assert len(arms)==210
        work.append((i,arms))
    print(now(),'Evaluating sealed choices',m['lock'],flush=True)
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        pieces=[]
        for future in as_completed([pool.submit(ev.predict,t) for t in work]):
            pieces.append(future.result())
            print(now(),len(pieces),'of 30 complete',flush=True)
        jobs={(b,r):pool.submit(pool_block,(b,r,[t for t in pieces if t[:2]==(r,b)])) for b,r in product(plan['screens'],[1,2])}
        allauc={};reference=None;checks=0
        for (b,r),future in jobs.items():
            y,data,n=future.result()
            if reference is None: reference=y
            assert np.array_equal(reference,y)
            for (op,rule,first),v in data.items(): allauc[op,rule,b,r,first]=v
            checks+=3*n
            print(now(),'block verified',b,r,n,flush=True)
    output=HERE/'public'
    output.mkdir(exist_ok=True)
    rows=[];distributions={}
    for op,rule in product(['single','double'],RULES):
        scores=[]
        for b,r,s in product(plan['screens'],(1,2),FIRST[1:]):
            v=allauc[op,rule,b,r,s]
            rows.append(dict(operator=op,rule=rule,screen=b,repeat=r,first=s,auroc=v[0]))
            scores.append(v)
        distributions[f'{op}_{rule}']=np.mean(scores,axis=0)
    pd.DataFrame(rows).to_csv(output/'oof.csv',index=False)
    np.savez_compressed(output/'draws.npz',**distributions)
    assert verify()==m
    save(output/'validation.json',dict(utc=now(),inputs=sha(HERE/'evaluation_inputs.json'),oof=sha(output/'oof.csv'),draws=sha(output/'draws.npz'),checks=checks,decision_lock=m['lock'],protocol=sha(HERE/'protocol.json'),fits=sum(p[-1] for p in pieces),archived_values_checked=2*6*2001,paired_draws=2000))
    print(now(),'AUROC means:',{k:float(a[0]) for k,a in distributions.items()})
if __name__=='__main__':main()

