"""Retrospective S46 illustration. Declare one target, a threshold and a ranking."""
import argparse,csv,json,sys
from pathlib import Path
from collections import Counter
from itertools import combinations
from statistics import mean
from decimal import Decimal as D
from rules import ROOT,RESULTS
sys.path.insert(0,str(ROOT/'cohort'))
from procedure import ORDER,START_SEEDS,MARGIN,GAIN,repeat_agreement,jaccard,choose,level
def example(target,minimum,ranking):
    if target not in ('mean','fixed') or ranking not in ('highest','guarded') or minimum not in ('0.875','0.879','0.880'):
        raise ValueError('This worked example covers only the declared choices in S46')
    folder=ROOT/'cohort/results'
    rows=json.loads((folder/'bank_audit.json').read_bytes())
    repeats=[repeat_agreement(rows,i) for i in (1,2)]
    with (folder/'single_seed_auroc.csv').open() as h:seeds=list(csv.DictReader(h))
    assert [int(t['first_seed']) for t in seeds]==list(range(10001,10101,5))
    with (folder/'summary.csv').open() as h:
        scores={v['rule']:D(v['auroc']) for v in csv.DictReader(h)
                if v['design']=='cv' and v['operator']=='single' and v['rule'] in ORDER}
    assert abs(mean(D(x['mean_auroc']) for x in seeds)-scores['run'])<D('1e-12')
    if target=='fixed':
        scores['run']=D(seeds[0]['mean_auroc'])
        for r,re in enumerate(repeats,1):
            fixed=[next(b['arms']['run'] for b in x['banks'] if b['first']==START_SEEDS[0] and b['operator']=='single')
                   for x in rows if x['repeat']==r]
            assert len(fixed)==5
            re['run']=mean(jaccard(u,v) for u,v in combinations(fixed,2))
    counts={k:dict(Counter(level(D(x[k]),D(minimum)) for x in seeds)) for k in ['repeat_1','repeat_2','mean_auroc']}
    status,highest,guarded=choose(scores,repeats,D(minimum))
    action=highest if ranking=='highest' else guarded
    return dict(source='TRANSBIG development example',target=target,minimum=minimum,margin=str(MARGIN),
                ranking=ranking,required_gain=str(GAIN) if ranking=='guarded' else None,
                order=list(ORDER),proposal_seeds=list(START_SEEDS),run_sets=20 if target=='mean' else 1,
                AUROC={k:str(v) for k,v in scores.items()},status=status,action=action,
                fold_J=[{k:float(r[k]) for k in ORDER} for r in repeats],sensitivity_all_sets=counts)
def validate(dec):
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    ref=example(dec['target'],dec['minimum'],dec['ranking'])
    if dec!=ref or dec['action'] not in ORDER:
        raise ValueError('No fitting allowed. Check decision integrity, deferral or redesign.')
    return dec['action']
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,opts in [('target',['mean','fixed']),('minimum',['0.875','0.879','0.880']),('ranking',['highest','guarded'])]:
        p.add_argument('--'+k,required=True,choices=opts)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=example(a.target,a.minimum,a.ranking)
    with a.out.open('x') as f:json.dump(result,f,indent=2)
    print(result['target'],result['status'],result['action'])
