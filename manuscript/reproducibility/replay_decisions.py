"""Reconstruct the representative from aggregate data using only the standard library."""
from pathlib import Path
from fractions import Fraction
from collections import Counter
from itertools import combinations
import json, sys

def choose(bank, slots, unique=False, delta=0.01):
    # Tied feature sets share a code. All distinct panels in these banks have
    # distinct mean scores. If this property changes a further tie key is needed.
    rank=bank['panel']
    scores=bank['score']
    if unique:
        slots=[min(i for i in slots if rank[i]==k) for k in sorted({rank[i] for i in slots})]
    high=max(scores[i] for i in slots)
    pool=[i for i in slots if high-scores[i]<=delta]
    if len(pool)==1: return rank[pool[0]]
    def criterion(i):
        avg=sum(Fraction(*bank['overlap'][i][j]) for j in pool if j!=i)/(len(pool)-1)
        return avg, scores[i]
    return rank[max(pool,key=criterion)]

def replay(banks):
    counts=Counter()
    for b in banks:
        slots=tuple(range(5))
        rank=b['panel']
        scores=b['score']
        assert len(rank)==len(scores)==len(b['overlap'])==5
        assert all(0<=s<=1 for s in scores)
        for i,j in combinations(slots,2):
            a,v=b['overlap'][i][j]
            assert 0<=a<=v and v==b['size'][i]+b['size'][j]-a
            assert b['overlap'][i][j]==b['overlap'][j][i]
            assert (rank[i]==rank[j])==(a==v)==(scores[i]==scores[j])
        chosen=choose(b,slots)
        best=rank[scores.index(max(scores))]
        without=choose(b,slots,unique=True)
        assert chosen==b['selected']
        counts['banks']+=1
        counts['has_repeats']+=len(set(rank))<5
        counts['single_panel']+=len(set(rank))==1
        counts['changed_from_best']+=chosen!=best
        counts['reverted_to_best']+=(chosen!=best and without==best)
        for n in (3,4):
            for subset in combinations(slots,n):
                if chosen in {rank[i] for i in subset}:
                    counts['available_'+str(n)]+=1
                    counts['retained_'+str(n)]+=chosen==choose(b,subset)
    return dict(counts)

def main():
    data=json.loads((Path(__file__).resolve().parent/'candidate_overlap.json').read_text(encoding='utf8'))
    assert sys.flags.optimize==0,'Run with assertions enabled'
    for group,expected in [('TCGA and AMP-AD',[42,27,9,7,3,319,304,185,181]),
                           ('Fixed screens',[12,10,6,1,1,103,100,56,53])]:
        result=replay(data[group])
        keys=['banks','has_repeats','single_panel','changed_from_best','reverted_to_best',
              'available_3','retained_3','available_4','retained_4']
        print(group,result)
        assert [result[k] for k in keys]==expected
if __name__=='__main__':main()
