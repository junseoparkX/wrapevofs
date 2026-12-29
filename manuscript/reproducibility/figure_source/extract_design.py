from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
from itertools import combinations
from io import BytesIO
import json
import pandas as pd
import numpy as np
out=Path(__file__).parent/'data'/'design'
out.mkdir(exist_ok=True,parents=True)
def extract(supplement):
    def raw(path):return supplement.read('WrapEvoFS_review/'+path)
    def obj(path):return json.loads(raw(path+'.json'))
    def csv(path):return pd.read_csv(BytesIO(raw(path+'.csv')))
    plan={tuple(row[:5]):row[5]['priority'] for key in ['tcga','transbig'] for row in obj('priority/results/'+key+'_plan') if row[0] in ('tcga','cv')}
    banks=defaultdict(dict)
    for b,u in zip(obj('tcga_exchange/banks'),obj('tcga_exchange/membership'),strict=True):
        if b['operator']!='single':continue
        k=('tcga',b['screen'],b['repeat'],b['fold'])
        selection=plan[(*k,b['first'])]
        banks[k][b['first']]=set(u['start'] if selection=='start' else u['masks'][b['selection'][selection]])
    for a in obj('cohort/results/bank_audit'):
        if a['repeat']>2:continue
        k=('cv','f',a['repeat'],a['fold'])
        for b in a['banks']:
            if b['operator']=='single':
                selection=plan[(*k,b['first'])]
                banks[k][b['first']]=set(a['fixed']['start'] if selection=='start' else b['arms'][selection])
    assert len(banks)==40 and len(plan)==800
    rows=[]
    for (design,scr,r,f),byseed in banks.items():
        assert len(byseed)==20 and len(set(map(len,byseed.values())))==1
        total=sum(len(u-v) for u,v in combinations(byseed.values(),2))
        rows.append([design,scr,r,f,'single','priority',total/190])
    cols=['design','screen','repeat','fold','operator','rule','mean_replacements']
    priority=pd.DataFrame(rows,columns=cols)
    tcga=csv('tcga_exchange/conditions').assign(design='tcga')
    cv=csv('cohort/results/splits').query("design=='cv'").assign(screen='f')
    full=pd.concat([priority,tcga[cols],cv[cols]],ignore_index=True)
    full=full.loc[full.rule.isin(['run','mode','priority','best','unique'])]
    assert len(full)==360 and not full.duplicated(cols[:-1]).any()
    full.to_csv(out/'conditions.csv',index=False)
    rep=csv('search_budget/repeats')
    rep=rep[rep.method.isin([b+'_'+k for b in ('4x3','8x5','16x10','32x20') for k in ('ga','no_cross','no_mut','uniform')])]
    rep=rep[rep.branch.isin(['svm_l1','xgboost','boruta_rf'])]
    assert len(rep)==96
    rep[['branch','repeat','method','mean_oof_auc']].to_csv(out/'budget.csv',index=False)
if __name__=='__main__':
    import sys
    with ZipFile(sys.argv[1]) as supplement:extract(supplement)
