"""Reconstruct initial-panel identity from training alone on all TRANSBIG singles."""
import sys,json,argparse,csv,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'cohort'))
import train
from design import SEEDS
def replay(job):
    data,archive,tmp,r,f=job
    bank=[]
    lock=train._lock
    def capture(*args):
        result=lock(*args)
        bank.append([list(z['features']) for z in result[0]])
        return result
    train._lock=capture
    train.OPS=['single']
    try:
        train.train_one((data,tmp,r,f))
    finally:
        train._lock=lock
    old,new=[json.loads((p/f'decisions_{r}_{f}.json').read_bytes()) for p in (archive,tmp)]
    assert old['fixed']==new['fixed'] and new['banks']==[b for b in old['banks'] if b['operator']=='single']
    rows=[]
    for b,panels,first in zip(new['banks'],bank,SEEDS,strict=True):
        assert b['first']==first
        start=set(old['fixed']['start'])
        d=[len(start-set(p)) for p in panels]
        assert max(d)<=1
        rows.append([r,f,first,d.index(0) if 0 in d else -1])
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','archive','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    assert __debug__ and train.frozen(a.archive)==json.loads((a.archive/'lock.json').read_bytes())['decisions']
    with tempfile.TemporaryDirectory() as tmp,ProcessPoolExecutor(a.workers) as ex:
        rows=sum(ex.map(replay,[(a.data,a.archive,Path(tmp),r,f) for r in (1,2,3) for f in range(1,6)]),[])
    assert len(rows)==300
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/'start_code.csv').open('x',newline='') as h:
        csv.writer(h).writerows([['repeat','fold','first','start_code']]+rows)
    print('Verified all 300 single-exchange banks and wrote start codes.')
