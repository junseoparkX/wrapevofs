"""Run in the controlled TCGA evaluation directory with evaluate_caps.py."""
import sys,os,argparse,hashlib,json,zipfile
from concurrent.futures import ProcessPoolExecutor
from rules import *
sys.path.insert(0,str(Path.cwd()))
import evaluate_caps as ev
import numpy as np
def block(rows):
    assert len(rows)==5
    ids=np.concatenate([z[2] for z in rows])
    order=np.argsort(ids)
    assert np.array_equal(ids[order],np.arange(491))
    y=np.concatenate([z[3] for z in rows])[order]
    w=ev.weights(y)
    cache={};scores={}
    for k in rows[0][4]:
        prob=np.concatenate([z[4][k] for z in rows])[order]
        token=prob.tobytes()
        if token not in cache:cache[token]=ev.auc(y,prob,w)
        scores[k]=cache[token]
    return y,scores
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(a):
    assert __debug__
    archive=a.archive
    lock=read(archive/'decision_lock.json')
    def check():
        assert len(lock['files'])==30
        assert digest(archive/'protocol.json')==lock['inputs']
        assert all(digest(archive/'private'/k)==v for k,v in lock['files'].items())
        assert digest('test.zip')==read(Path('evaluation_lock.json'))['inputs']['test.zip']
        with zipfile.ZipFile('test.zip') as z:
            assert all(digest(Path('test')/k)==h for k,h in json.loads(z.read('test/tests.json')).items())
    check()
    src=plan(a.out,True)
    jobs=[]
    for i in range(30):
        t=read(archive/'private'/f'train{i}.json')
        r,f,b=t['key']
        assert tuple(t['key'])==ev.keys[i]
        panels={}
        for row in t['rows']:
            s=row['first']
            if s==42:continue
            for rule,arm in src['tcga',b,r,f,s].items():
                panels[rule,s]=row['single'][arm]
        assert len(panels)==100
        jobs.append((i,panels))
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/'tcga_plan.json').open('x') as h:
        json.dump([[*k,v] for k,v in sorted(src.items())],h)
    print('Sealed 600 banks. Starting paired evaluation.',flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows=list(ex.map(ev.predict,jobs))
        print('Fits',sum(z[-1] for z in rows),flush=True)
        blocks=list(ex.map(block,[[t for t in rows if t[:2]==(r,b)] for b in ev.plan['screens'] for r in [1,2]]))
    check()
    assert all(np.array_equal(y,blocks[0][0]) for y,z in blocks)
    scores={k:np.mean([z[k,s] for _,z in blocks for s in SEEDS],axis=0) for k in METHODS}
    with np.load(ROOT/'tcga_exchange/draws.npz') as ref:
        for k in ('start','run','mode'):
            np.testing.assert_allclose(scores[k],ref['single_'+k],atol=1e-12,rtol=0)
    np.savez_compressed(a.out/'tcga.npz',**scores)
    print({k:float(x[0]) for k,x in scores.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    main(p.parse_args())
