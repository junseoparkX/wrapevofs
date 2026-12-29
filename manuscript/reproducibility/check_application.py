"""Audit Tables 2, S45 to S48 and Figure S36. Only released aggregate records are needed."""
import csv,json,sys,subprocess
from pathlib import Path
from decimal import Decimal as D
root=Path(__file__).resolve().parent
def rows(file):
    with (root/file).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    if not __debug__:raise RuntimeError('Assertions are required.')
    for name in ['cohort/seed_sensitivity.py','screen_order/check_order.py','expression/refit_pairs.py']:
        subprocess.run([sys.executable,'-B',name],cwd=root,check=True)
    lines=subprocess.check_output([sys.executable,'-B','pair_decomposition.py'],cwd=root,text=True).splitlines()
    for line,row in zip(lines,rows('initial_choice.csv'),strict=True):
        name,payload=line.split(' ',1);data=json.loads(payload)
        assert name==row['design']
        c=data['counts'];s=data['totals']
        assert c['starts_lost']==0 and c['changed']>=c['starts_gained']
        assert [c['changed'],c['starts_gained'],c['switch'],c['other'],s['switch'],s['other'],s['M']-s['J'],s['J']-s['V']]==[int(x) for k,x in row.items() if k!='design']
        print(name,'changed-start and other pairs:',c['switch'],c['other'],'net reductions:',s['switch'],s['other'])
    estimates={(x['dataset'],x['method']):x for x in rows('expression/reference/summary.csv')}
    comparisons={(x['dataset'],x['method'],x['reference']):x for x in rows('expression/reference/paired.csv')}
    for task,k,vals in [('hatzis',7,[.8813,.8739,.6065,.3861,-.00747,-.02033,.00385]),('hatzis_no_esr1',8,[.8791,.8860,.5919,.3861,.00681,-.00605,.02011])]:
        start,adapt=[estimates[task,label] for label in ['grouped_seed','adaptive']]
        pair=comparisons[task,'adaptive','grouped_seed']
        assert int(start['size'])==int(adapt['size'])==k
        assert abs(D(adapt['test_auc'])-D(start['test_auc'])-D(pair['delta_auc']))<D('1e-12')
        assert abs(D(adapt['refit_jaccard'])-D(start['refit_jaccard'])-D(pair['delta_jaccard']))<D('1e-12')
        actual=[round(float(x[metric]),4) for metric in ['test_auc','refit_jaccard'] for x in [start,adapt]]
        actual.extend(round(float(pair[k]),5) for k in ['delta_auc','lower','upper'])
        assert actual==vals,(task,actual)
    print('Tables 2, S45-S48 and S36 inputs verified.')
if __name__=='__main__':main()
