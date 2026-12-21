"""Table S46C and Figure S36. Twenty preset groups of five seeds, two CV repeats."""
import argparse,csv,json
from collections import Counter
from decimal import Decimal as D
from pathlib import Path
from statistics import mean
from procedure import level, MARGIN

def check(root):
    def rows(name):
        with (root/name).open(newline='',encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    results=rows('single_seed_auroc.csv')
    order=json.loads(Path(__file__).with_name('plan.json').read_bytes())['first_seeds']
    assert [int(x['first_seed']) for x in results]==order==list(range(10001,10101,5))
    scores=[]
    for x in results:
        a,b,v=map(D,[x['repeat_1'],x['repeat_2'],x['mean_auroc']])
        assert 0<=a<=1 and 0<=b<=1 and abs((a+b)/2-v)<D('1e-12')
        assert int(x['last_seed'])==int(x['first_seed'])+4
        scores.append(v)
    ref,=[D(x['auroc']) for x in rows('summary.csv') if (x['design'],x['operator'],x['rule'])==('cv','single','run')]
    assert abs(mean(scores)-ref)<D('1e-12')
    assert MARGIN==D('0.001')
    out=[]
    for a,expected in [('0.875',(17,3,0)),('0.879',(10,3,7)),('0.880',(10,1,9))]:
        states=[level(v,D(a)) for v in scores];freq=Counter(states)
        counts=tuple(freq[k] for k in ('pass','hold','fail'))
        assert counts==expected
        assert level(D(a)-MARGIN,D(a))==level(D(a)+MARGIN,D(a))=='hold'
        out.append([a,level(ref,D(a)),*counts,states[0]])
    assert round(scores[0],5)==D('0.87547')
    assert round(min(scores),5)==D('0.87436') and round(max(scores),5)==D('0.88567')
    print('minimum,mean_decision,pass,hold,fail,first_set_decision')
    for row in out:print(','.join(map(str,row)))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',nargs='?',type=Path,default=Path(__file__).parent/'results')
    check(p.parse_args().results)
