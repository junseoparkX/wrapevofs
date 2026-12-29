"""Read the immutable study archive and export anonymous five-run compositions."""
from pathlib import Path
from zipfile import ZipFile
import csv, json, io, sys
import pandas as pd
import numpy as np

def extract(zipfile):
    root=Path(__file__).parent/'data'/'ampad'/'main'
    ref=pd.read_csv(root/'objective.csv')
    rows=[]
    with ZipFile(zipfile) as z:
        prefix='WrapEvoFS_review/'
        sets=json.loads(z.read(prefix+'candidate_overlap.json'))['TCGA and AMP-AD']
        audit=csv.DictReader(io.StringIO(z.read(prefix+'vote_audit.csv').decode()))
        for a in audit:
            if not a['condition'].startswith('ampad__'):continue
            _,center,screen=a['condition'].split('__')
            b=sets[int(a['index_1based'])-1]
            choices=b['panel']
            best=max(b['score'])
            names={key:chr(65+i) for i,key in enumerate(dict.fromkeys(choices))}
            assert len(choices)==5 and b['selected']==int(a['run_vote'])
            fit=ref.loc[ref.condition.str.startswith(center+'|'+screen+'|')]
            assert len(fit)==2 and (fit.updated_distinct_masks==len(names)).all()
            eligible=[best-v<=.01 for v in b['score']]
            assert (fit.updated_pool_size==sum(eligible)).all()
            for j,v in enumerate(choices):
                selected=v==b['selected']
                if selected:
                    assert eligible[j]
                    np.testing.assert_allclose(fit.updated_lock_score,b['score'][j],rtol=0,atol=1e-12)
                rows.append([fit.Center.iloc[0],fit.Branch.iloc[0],j+1,names[v],eligible[j],selected])
    result=pd.DataFrame(rows,columns=['Center','Branch','Run','Panel','Eligible','SelectedPanel'])
    assert len(result)==60 and not result.duplicated(['Center','Branch','Run']).any()
    result.to_csv(root/'run_panels.csv',index=False)
if __name__=='__main__':extract(sys.argv[1])
