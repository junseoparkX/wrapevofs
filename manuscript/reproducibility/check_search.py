"""Verify the aggregate inputs to Figures S33 and S34. Run with assertions enabled."""
import csv
from pathlib import Path
from statistics import mean
from math import isclose
root=Path(__file__).resolve().parent
def rows(p):
    with (root/p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def close(a,b):
    assert isclose(float(a),float(b),abs_tol=1e-10),(a,b)
def index(records):
    tab={(r["screen"],r["cap"],r["method"]):r for r in records}
    assert len(tab)==len(records)
    for (screen,k,m),q in tab.items():
        close(q['auc'],mean(float(q[x]) for x in ['auc_r1','auc_r2']))
        if screen=='equal_mean':
            for x in ['auc','jaccard']:
                close(q[x],mean(float(tab[s,k,m][x]) for s in ['svm_l1','xgboost','boruta_rf']))
    return tab
def check(table,data):
    for r in data:
        s,k,m=r['screen'],r['cap'],r['method']
        a,b=table[s,k,m],table[s,r.get('refcap',k),r['reference']]
        for v in ['auc','jaccard']:close(r['delta_'+v],float(a[v])-float(b[v]))
        assert float(r['low'])<=float(r['high'])
def includes_zero(items,n):
    assert len(items)==n and all(float(r['low'])<=0<=float(r['high']) for r in items)
caps=index(rows('screen_sensitivity/summary.csv')+rows('screen_sensitivity/extended_summary.csv'))
pairs=rows('screen_sensitivity/paired_differences.csv')+rows('screen_sensitivity/extended_differences.csv')
check(caps,pairs)
includes_zero([r for r in pairs if r['screen']=='equal_mean' and r['contrast']=='GA_vs_Random'],28)
folds=[r for r in rows('screen_sensitivity/fold_diagnostics.csv') if r['method']=='group_seed']
unique={(r['screen'],r['repeat'],r['fold'],r['screened']):r for r in folds}
assert len(folds)==120 and len(unique)==91 and sum(int(r['legal_swaps']) for r in unique.values())==44249
assert all(r['mode']=='exchange' and int(r['screened'])==min(int(r['eligible']),int(r['cap'])) for r in folds)
assert len({(r['screen'],r['repeat'],r['fold'],r['screened']) for r in folds if r['cap'] in ['100','500']})==50
for r in rows('screen_sensitivity/extended_folds.csv'):
    if r['method'].startswith('64x32'):
        assert int(r['exhausted'])==1 and int(r['match'])==1
ex=index(rows('exchange_distance/summary.csv'))
pairs=rows('exchange_distance/paired.csv')
check(ex,pairs)
vs=[r for r in pairs if r['screen']=='equal_mean' and r['contrast']=='vs_single' and r['method'].endswith('_ga')]
includes_zero(vs,8)
assert all(float(r['delta_jaccard'])<0 for r in vs)
for key,r in ex.items():
    if key in caps:
        for v in ['auc','jaccard']:close(r[v],caps[key][v])
    if r['method']!='group_seed':
        assert sum(float(r[x]) for x in ['unchanged','one','two'])==float(r['n_folds'])
folds=rows('exchange_distance/folds.csv')
assert len(folds)==720
for r in folds:
    assert int(r['proposals_per_run'])=={'4x3':12,'8x5':40}[r['budget']]
    if r['mode']=='double':assert r['changes']!='1'
    if r['mode']=='single':assert r['changes']!='2'
print('Verified 28 cap-by-budget contrasts, eight exchange contrasts and the aggregate inputs for S33 and S34.')
