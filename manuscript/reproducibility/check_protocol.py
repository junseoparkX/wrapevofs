"""Offline checks for the applied examples, TCGA budgets and expression refits."""
from pathlib import Path
import csv, json, subprocess, sys
from statistics import mean

HERE = Path(__file__).resolve().parent

def rows(path):
    with (HERE/path).open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))

def verify():
    diagnostics = rows('search_budget/diagnostics.csv')
    for arm in ['ga','matched0','matched1','matched2','uniform']:
        a = [r for r in diagnostics if r['budget']=='4x3' and r['arm']==arm]
        assert len(a)==30 and all(int(r['actual_per_run'])==12 for r in a)
        slots = sum(5*int(r['actual_per_run']) for r in a)
        unique = sum(int(r['unique_over_five']) for r in a)
        coverage = mean(int(r['unique_over_five'])/int(r['possible']) for r in a)
        assert slots==1800
        if arm=='uniform':
            assert unique==1670
        else:
            assert slots-unique==95 and unique==1705
            assert unique+len(a)*len(range(5,9))==1825
            assert round(100*coverage,2)==18.75
        print(arm, slots, unique, 'exchanges, mean coverage %.2f%%' % (100*coverage))
    v=rows('vote_audit.csv')
    for i, n in [(1,1),(5,5)]:
        bank = next(r for r in v if r['group']=='TCGA and AMP-AD' and int(r['index_1based'])==i)
        assert int(bank['eligible_panels'])==1 and int(bank['eligible_runs'])==n
    fixed=rows('fixed_screens/development.csv')
    assigned=[r for r in fixed if r['mode']=='exchange']
    assert len(assigned)==10
    no_move=[r['task'] for r in assigned if r['groups']==r['seed_n']]
    assert no_move==['RADIOMICS__stable_1346__boruta_rf']
    ref=rows('expression/reference/summary.csv')
    for dataset,count in [('stjude',8),('hatzis',7)]:
        for method,size,avg in [('grouped_seed',count,8.),('seeds_only',8,7.6)]:
            r=next(r for r in ref if r['dataset']==dataset and r['method']==method)
            assert int(r['size'])==size and float(r['mean_refit_size'])==avg
    trace=json.loads((HERE/'expression/reference/probe_trace.json').read_bytes())
    probes=rows('expression/reference/conditional/Hatzis_probes.csv')
    for name,x in trace.items():
        for method,col in [('adaptive','Adaptive refits (of 5)'),('grouped_seed','Initial refits (of 5)')]:
            for p in ('215867_x_at','204508_s_at'):
                r=next(s for s in probes if s['Analysis']==name and s['Affymetrix probe ID']==p)
                assert r['GPL96 gene symbol']=='CA12' and int(r[col])==x[method+'_'+p]
            assert x[method+'_any_CA12']==5
    assert trace['hatzis']['size_only_shared']==1
    print('Vote examples, fixed-screen feasibility and refit denominators verified.')
    result = subprocess.check_output([sys.executable, '-B', 'cohort/procedure.py'],cwd=HERE)
    assert json.loads(result)==json.loads((HERE/'cohort/results/procedure.json').read_bytes())
    print('Verified Table S46 and all illustrative decisions.')
    for filename in ['expression/conditional.py','interactions/replay.py']:
        subprocess.run([sys.executable,'-B',filename,'check'],cwd=HERE,check=True)
    print('Protocol checks complete.')

if __name__=='__main__':
    verify()
