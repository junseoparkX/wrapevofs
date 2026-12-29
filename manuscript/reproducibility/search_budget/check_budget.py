"""Check the aggregate values in Figure 5 with the Python standard library."""
import csv,math
from pathlib import Path
base=Path(__file__).resolve().parent
def table(file):
    with (base/(file+'.csv')).open(encoding='utf-8',newline='') as handle:
        return list(csv.DictReader(handle))
def same(a,b):
    if not math.isclose(float(a),float(b),abs_tol=1e-12,rel_tol=0):
        raise ValueError((a,b))
def mean(t,key):
    return sum(float(u[key]) for u in t)/len(t)
def verify():
    summary={r['method']:r for r in table('summary') if r['branch']=='equal_mean'}
    repeats=table('repeats')
    conditions=table('diagnostics')
    contrasts={(r['method'],r['reference']):r for r in table('contrasts') if r['branch']=='equal_mean'}
    ref={r['method']:r for r in table('exploratory_recovery') if r['branch']=='equal_mean'}
    same(len(conditions),840)
    for s in ['4x3','8x5','16x10','32x20']:
        pop,gen=map(int,s.split('x'))
        for arm in ['ga','uniform','no_cross','no_mut','matched0','matched1','matched2']:
            key=s+'_'+arm
            stats=summary[key]
            runs=[r for r in repeats if r['method']==key]
            rows=[r for r in conditions if r['method']==key]
            same(len(rows),30)
            same(len(runs),6)
            for k in ['mean_oof_auc','mean_size','across_fold_jaccard','macro_auprc','balanced_accuracy']:
                same(mean(runs,k),stats[k])
            for r in rows:
                same(r['actual_per_run'],min(pop*gen,int(r['possible'])))
                same(float(r['unique_over_five'])/float(r['possible']),r['coverage'])
                if arm.startswith('matched'):
                    other=next(x for x in conditions if x['method']==s+'_ga' and all(x[k]==r[k] for k in ('branch','repeat','fold')))
                    same(other['unique_over_five'],r['unique_over_five'])
            matches=sum(int(r['same_as_exhaustive']) for r in rows)
            same(matches,ref[key]['final_matches'])
            same(matches,stats['same_as_exhaustive'])
            if arm!='ga':
                cr=contrasts[s+'_ga',key]
                same(float(summary[s+'_ga']['mean_oof_auc'])-float(stats['mean_oof_auc']),cr['delta_auc'])
                same(float(summary[s+'_ga']['across_fold_jaccard'])-float(stats['across_fold_jaccard']),cr['delta_jaccard'])
                if not float(cr['lower'])<=float(cr['delta_auc'])<=float(cr['upper']):raise ValueError('interval')
                if s=='32x20':
                    same(matches,30)
                    for k in ['lower','upper','delta_auc']:same(cr[k],0)
    print('Verified 28 settings, 840 conditions and aggregate contrasts.')
if __name__=='__main__':verify()
