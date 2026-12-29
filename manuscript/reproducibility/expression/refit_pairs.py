"""Display and verify all ten probe intersections per procedure (Table S47).
Inputs contain feature lists for the grouped start and adaptive selection only.
"""
import json,csv
from pathlib import Path
from collections import Counter
from itertools import combinations
from fractions import Fraction
ref=Path(__file__).resolve().parent/'reference'
def records(k):
    with (ref/k).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def check():
    if not __debug__:raise RuntimeError('Assertions are required')
    inputs=json.loads((ref/'refit_probes.json').read_bytes())
    summary={(x['dataset'],x['method']):x for x in records('summary.csv')}
    lookup={(x['Analysis'],x['Affymetrix probe ID']):x for x in records('conditional/Hatzis_probes.csv')}
    assert list(sorted(inputs))==['hatzis','hatzis_no_esr1']
    all_ids=set()
    for task,panels in inputs.items():
        assert len(panels)==6
        for method,column in [('grouped_seed','Initial'),('adaptive','Adaptive')]:
            full,*fits=[set(k[method]) for k in panels]
            assert len(full)==int(summary[task,method]['size'])
            assert all(len(p)==8 for p in fits)
            probes=full.union(*fits)
            for u in probes:
                all_ids.add((task,u))
                values=lookup[task,u]
                assert (u in full)==int(values['Full '+column.lower()+' (1=yes)'])
                assert sum(u in p for p in fits)==int(values[column+' refits (of 5)'])
            intersect=[len(a&b) for a,b in combinations(fits,2)]
            assert len(intersect)==10
            jac=sum(Fraction(i,16-i) for i in intersect)/10
            assert abs(float(jac)-float(summary[task,method]['refit_jaccard']))<1e-12
            print(task,method,intersect,'counts',sorted(Counter(intersect).items()),'mean',str(jac),round(float(jac),8))
    assert all_ids==set(lookup)
    print('Verified all probe frequencies and 40 within-procedure refit comparisons.')
if __name__=='__main__':check()
