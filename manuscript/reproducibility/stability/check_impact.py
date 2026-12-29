"""Read-only post hoc analysis of the published TCGA stability records.
Run in manuscript/reproducibility/stability with python3 -B check_impact.py.
Only standard-library modules are required. No patient-level data or refits.
"""
import csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
from fractions import Fraction
from statistics import mean

for name,expected in [
 ('choices.json','40e8c429577d20e020f1396e8ce086491cd1fe1b8a1094860fce239811dcee85'),
 ('overlaps.csv','915cd0a74f33e69402cbd1468294e6dc819591ac7038a2d8ff62f16f1415c753')]:
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected

rows=defaultdict(dict)
for r in csv.DictReader(open('overlaps.csv',encoding='utf8')):
    if r['comparison']!='seed': continue
    i,u=int(r['intersection']),int(r['union'])
    assert (u-i) in (0,2,4)
    key=tuple(r[k] for k in ['screen','repeat','fixed','left','right'])
    assert key not in rows[r['arm']]
    rows[r['arm']][key]=(u-i)//2
assert len(rows['run'])==5700
def cmp(values):
    return [sum(x<0 for x in values),sum(x==0 for x in values),sum(x>0 for x in values)]
results={}
for rule,comp in sorted(rows.items()):
    assert comp.keys()==rows['run'].keys()
    conditions=defaultdict(list)
    for key,value in comp.items():
        conditions[key[:3]].append(rows['run'][key]-value)
    assert len(conditions)==30 and all(len(v)==190 for v in conditions.values())
    results[rule]=dict(n=len(comp),histogram=[sum(x==d for x in comp.values()) for d in range(3)],
        mean_replacements=mean(comp.values()),
        at_most_one=sum(x<=1 for x in comp.values())/len(comp),
        run_minus_rule=mean(rows['run'].values())-mean(comp.values()),
        paired_fewer_equal_more=cmp([x for v in conditions.values() for x in v]),
        conditions_fewer_equal_more=cmp([sum(v) for v in conditions.values()]),
        reduction_by_screen={s: -mean(x for k,v in conditions.items() if k[0]==s for x in v)
          for s in sorted(set(k[0] for k in conditions))})
    record=next(r for r in csv.DictReader(open('corrected_summary.csv')) if r['screen']=='all' and r['rule']==rule)
    assert abs(results[rule]['histogram'][0]/5700-float(record['exact_match']))<1e-12

stats=Counter()
for b in json.loads(Path('choices.json').read_bytes()):
    p,s,d,k=(b[key] for key in ['panel','scores','distance','k'])
    el=[i for i in range(5) if max(s)-s[i]<=.01]
    c=Counter(p[i] for i in el)
    assert 5<=k<=8
    assert all(d[i][j] in [0,1,2] for i in el for j in el)
    T={i:sum(k-d[i][j] for j in el) for i in c}
    J={i:sum(Fraction(k-d[i][j],k+d[i][j]) for j in el) for i in c}
    for i in c:
        for j in c:
            assert (J[i]>J[j])==((T[i],c[i])>(T[j],c[j]))
            assert (J[i]==J[j])==((T[i],c[i])==(T[j],c[j]))
    assert max(c,key=lambda i:(T[i],c[i],s[i]))==b['selection']['run']
    stats['verified']+=1
    if b['first']==42: continue
    h=b['selection']['run']
    mode=b['selection']['mode']
    stats['top_jaccard_tie']+=int(sum(x==max(J.values()) for x in J.values())>1)
    stats['all_five']+=int(len(el)==5)
    stats['multiple_distinct']+=int(len(c)>1)
    if len(c)>1:
        t=sum(x==max(c.values()) for x in c.values())>1
        stats['frequency_tie' if t else 'unique_mode']+=1
        if h!=mode: stats['mode_diff_tie' if t else 'mode_diff_unique']+=1
    if len(c)>1 and len(c)<len(el):
        stats['repeated_alternatives']+=1
        stats['repeated_diff']+=int(h!=mode)
    if c[h]<max(c.values()):
        stats['lower_frequency']+=1
        assert len(el)==5 and c[h]==1 and max(c.values())==2
        assert sum(d[h][j]==1 for j in el)==4
        assert all(sum(d[i][j]==1 for j in el)==1 for i in c if c[i]==2)
# Independent second count uses ordered pairs of eligible distinct panel labels.
from itertools import combinations
audit=Counter()
for b in json.loads(Path("choices.json").read_text()):
    if b["first"]==42: continue
    idx=[j for j,score in enumerate(b['scores']) if max(b['scores'])-score<=.01]
    panel=[b['panel'][i] for i in idx]
    labels=sorted(set(panel))
    if len(labels)<2:continue
    ties=sorted([panel.count(n) for n in labels], reverse=True)
    if ties[0]==ties[1]:
        audit['frequency']+=1
        if ties[0]==1: audit['frequency_no_repeats']+=1
        if b['selection']['mode']!=b['selection']['run']:audit['different']+=1
    vals=[]
    for x in labels:
        d=b['distance'][x]
        m=b['k']
        vals.append(sum(Fraction(m-d[y],m+d[y]) for y in idx if y!=x))
    vals.sort()
    if vals[-1]==vals[-2]:audit['Jaccard']+=1
assert audit['frequency']==stats['frequency_tie']==243
assert audit['Jaccard']==stats['top_jaccard_tie']==211
assert audit['different']==stats['mode_diff_tie']==45
assert audit['frequency_no_repeats']==237
assert stats['verified']==630
print(json.dumps({'replacements':results,'choices':stats,'second_check':audit},sort_keys=True,indent=2))

