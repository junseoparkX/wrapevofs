"""Sensitivity checks on the released summary records. Run from WrapEvoFS_review.
Hatzis gene symbols are a
sensitivity calculation limited to the archived lists, not assay targets.
"""
from pathlib import Path
import csv,json
from decimal import Decimal as D
from itertools import combinations
from collections import Counter,defaultdict
from statistics import mean
from fractions import Fraction as F
def rows(k):
 with open(k,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def load(k):return json.loads(Path(k).read_bytes())
def j(a,b):return F(len(a&b),len(a|b))
def main():
 seeds=rows('cohort/results/single_seed_auroc.csv')
 assert [int(z['first_seed']) for z in seeds]==list(range(10001,10101,5))
 auc={z['rule']:D(z['auroc']) for z in rows('cohort/results/summary.csv') if (z['operator'],z['design'])==('single','cv')}
 print('First seed set',seeds[0])
 for t in (875,879,880):
  def state(v):
   diff=D(v)*1000-D(t)
   return 'pass' if diff>1 else 'fail' if diff<-1 else 'hold'
  def decide(score):
   vals=[state(v) for v in (auc['start'],score,auc['rfe'])]
   return vals,'eligible' if 'pass' in vals else 'defer' if 'hold' in vals else 'redesign'
  print('Minimum',t/1000,'order start vote RFE. Mean',decide(auc['run']),'first',decide(seeds[0]['mean_auroc']))
  for key in ('repeat_1','repeat_2'):
   passing=[r['first_seed'] for r in seeds if state(r[key])=='pass']
   print(key,'states',dict(Counter(state(r[key]) for r in seeds)),'pass sets',','.join(passing) if len(passing)<10 else len(passing))
 byscreen=defaultdict(int)
 for z in rows('tcga_exchange/conditions.csv'):
  if z['operator']=='single' and z['rule'] in ('mode','run'):
   num=190*D(z['mean_replacements'])
   assert abs(num-round(num))<D('1e-8')
   byscreen[z['screen']]+=round(num)*(1 if z['rule']=='mode' else -1)
 print('TCGA M-V net count by screen',dict(byscreen))
 probes={(r['Analysis'],r['Affymetrix probe ID']):r['GPL96 gene symbol'] for r in rows('expression/reference/conditional/Hatzis_probes.csv')}
 for task,allrows in load('expression/reference/refit_probes.json').items():
  for method in ('grouped_seed','adaptive'):
   raw=[set(row[method]) for row in allrows[1:]]
   unknown=set(p for v in raw for p in v if not probes[task,p])
   print(task,method,'probe J',float(mean(j(u,v) for u,v in combinations(raw,2))),'unannotated unique probe count',len(unknown))
   for rule in ['keep_as_unique','drop'] if unknown else ['keep_as_unique']:
    # Collapse identical nonempty symbols, never infer an unmapped gene.
    genes=[{probes[task,p] or ('unmapped',p) for p in v if probes[task,p] or rule=='keep_as_unique'} for v in raw]
    for label,sets in [('probe',raw),('symbol',genes)]:
     print(label,'totals removed and added, refits i to j for i < j',sum(len(a-b) for a,b in combinations(sets,2)),sum(len(b-a) for a,b in combinations(sets,2)))
    print(' 1 to 4 symbol losses/additions',len(genes[0]-genes[3]),len(genes[3]-genes[0]))
    print(' ',rule,'set sizes',[len(v) for v in genes],'mean symbol J',float(mean(j(u,v) for u,v in combinations(genes,2))),'pair 1/4',str(j(raw[0],raw[3])),str(j(genes[0],genes[3])))
if __name__=='__main__': main()

