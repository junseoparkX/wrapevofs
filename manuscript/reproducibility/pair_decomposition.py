"""Run in the extracted computational supplement. python -B pair_decomposition.py"""
import json,csv,hashlib
from collections import Counter,defaultdict
from itertools import combinations
from fractions import Fraction
from pathlib import Path
def read(path):return json.loads(Path(path).read_bytes())
manifest=read("SHA256.json")
for name in ["tcga_exchange/banks.json","tcga_exchange/membership.json","cohort/results/bank_audit.json"]:
 assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==manifest[name]
sets={k:defaultdict(dict) for k in ['TCGA','TRANSBIG','Hospital']}
def add(group,condition,first,score,code,dist,start,panel,record,size):
 eligible=[i for i,v in enumerate(score) if max(score)-v<=0.01]
 count=Counter(code[i] for i in eligible)
 w={c:sum(Fraction(size-dist[c][i],size+dist[c][i]) for i in eligible) for c in count}
 def best(key):
  picks=[c for c in count if key(c)==max(key(i) for i in count)]
  assert len(picks)==1
  return picks[0]
 m=best(lambda c:(count[c],score[c]))
 j=best(lambda c:(count[c],w[c],score[c]))
 v=best(lambda c:(w[c],score[c]))
 assert j in [v,m] and record['mode']==m and record['run']==v
 assert first not in sets[group][condition]
 sets[group][condition][first]=[frozenset(panel[c]) for c in (m,j,v)]+[frozenset(start)]
for b,m in zip(read('tcga_exchange/banks.json'),read('tcga_exchange/membership.json'),strict=True):
 if b['operator']=='single':add('TCGA',(b['screen'],b['repeat'],b['fold']),b['first'],b['scores'],b['panel'],b['distance'],m['start'],m['masks'],b['selection'],b['k'])
for r in read('cohort/results/bank_audit.json'):
 for b in r['banks']:
  if b['operator']=='single':
   names={b['indices'][k]:b['arms'][k] for k in ['run','mode']}
   add('Hospital' if r['repeat']==3 else 'TRANSBIG',(r['repeat'],r['fold']),b['first'],b['dev'],b['code'],b['distance'],r['fixed']['start'],names,b['indices'],8)
for tag,data in sets.items():
 counts=Counter();sums=Counter()
 for per in data.values():
  assert len(per)==20
  for m,j,v,z in per.values():
   counts['starts_gained']+=m!=z==j
   counts['starts_lost']+=m==z!=j
   counts['changed']+=m!=j
   counts['all_differences']+=m!=v
   counts['voting_returned_start']+=m!=v==z
  for x,y in combinations(per.values(),2):
   assert x[3]==y[3]
   flag=any((a[0]==a[3])!=(a[1]==a[3]) for a in [x,y])
   g='switch' if flag else 'other'
   counts[g]+=1
   vals=[len(x[k]-y[k]) for k in range(3)]
   for k,i in zip(['M','J','V'],vals):sums[k]+=i
   sums[g]+=vals[0]-vals[1]
 assert sums['switch']+sums['other']==sums['M']-sums['J']
 assert [sums[i] for i in 'MJV']=={'TCGA':[4732,4529,4520],'TRANSBIG':[1723,1581,1565],'Hospital':[492,481,481]}[tag]
 print(tag,json.dumps(dict(counts=counts,totals=sums),sort_keys=True))
