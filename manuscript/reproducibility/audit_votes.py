"""Replay voting for 54 banks and check the exported bank-level audit."""
import json,csv,sys
from fractions import Fraction
from pathlib import Path
from replay_decisions import choose
root=Path(__file__).resolve().parent
def measure(b):
    s,p,o=b['score'],b['panel'],b['overlap']
    pool=[i for i,v in enumerate(s) if max(s)-v<=.01]
    def tally(i):return sum(o[i][j][0] for j in pool if j!=i),s[i]
    def J(i,j):return Fraction(*o[i][j])
    win=choose(b,range(5));unique=choose(b,range(5),True)
    h=p[s.index(max(s))]
    assert win==b['selected']
    i=p.index(win)
    fv=p[max(pool,key=tally)]
    other=[p.index(k) for k in sorted(set(p)) if k!=win]
    def mean(js):return float(sum(J(i,j) for j in js)/len(js)) if js else ''
    return dict(best=h,run_vote=win,unique_vote=unique,intersection_vote=fv,changed_if_unique=int(win!=unique),eligible_runs=len(pool),eligible_panels=len(set(p[j] for j in pool)),distinct_panels=len(set(p)),winning_score=s[i],gap=max(s)-s[i],size=b['size'][i],mean_J_other_distinct=mean(other),mean_J_other_eligible_runs=mean([j for j in pool if i!=j]))
def example():
    import random
    rng=random.Random(372)
    for _ in range(20000):
        sets=[set(rng.sample(range(12),5)) for i in range(5)]
        if len(set(map(frozenset,sets)))!=5:continue
        raw=[sum(len(a&b) for b in sets if b!=a) for a in sets]
        jacs=[sum(Fraction(len(a&b),len(a|b)) for b in sets if b!=a)/4 for a in sets]
        if raw.count(max(raw))==jacs.count(max(jacs))==1 and raw.index(max(raw))!=jacs.index(max(jacs)):
            return [dict(panel=i,features=sorted(a),total_intersection=raw[i],mean_J=str(jacs[i])) for i,a in enumerate(sets)]
    raise ValueError()
if __name__=='__main__':
    data=json.loads((root/'candidate_overlap.json').read_text())
    rows=list(csv.DictReader((root/'vote_audit.csv').open(encoding='utf8')))
    assert len(rows)==54 and len(set(r['condition'] for r in rows))==54
    for row in rows:
        b=data[row['group']][int(row['index_1based'])-1]
        assert all(str(v)==row[k] for k,v in measure(b).items()),row['condition']
    print('All 54 rows verified. Choices that change after removing duplicate votes')
    for row in rows:
        if row['changed_if_unique']=='1':print(row['condition'],row['run_vote'],'to',row['unique_vote'])
    print('Same choice as total intersection',sum(t['run_vote']==t['intersection_vote'] for t in rows))
    print('Synthetic counterexample, five equal-size, equally scoring panels')
    print(json.dumps(example()))
