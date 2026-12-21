"""Verify original and extended exports, decision examples and plot data."""
from rules import *
from target import example,validate
import hashlib,subprocess,sys,numpy as np
from itertools import combinations,product
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def make(folder):
    rows=[]
    for r in product(['mean','fixed'],['0.875','0.879','0.880'],['highest','guarded']):
        dec=example(*r)
        if dec['action'] in ['start','rfe','run']:assert validate(dec)==dec['action']
        else:
            try:validate(dec)
            except ValueError:pass
            else:raise AssertionError('Unexpected permission to refit')
        if r[1]=='0.879':
            assert dec['action']==('run' if r[0]=='mean' else 'redesign')
            assert [d.get('pass',0) for d in dec['sensitivity_all_sets'].values()]==[20,3,10]
        rows.append(dec)
    plots={}
    for (g,b,r,f,s),src,t,a in records():
        plots.setdefault((b,r,f),[]).append(set(a[src['priority']]))
    freq=Counter(len(a-b) for items in plots.values() for a,b in combinations(items,2))
    assert sum(freq.values())==5700 and sum(k*v for k,v in freq.items())==4507
    return {'priority_counts':[freq[i] for i in range(3)],'policies':rows}
if __name__=='__main__':
    assert __debug__
    old=read(ROOT/'cohort/results/audit.json')
    new=read(RESULTS/'seed_export_audit.json')
    assert old['evaluation']==sha(ROOT/'priority/original_evaluate.py')
    assert new['evaluation']==sha(ROOT/'cohort/evaluate.py')
    assert old['inputs']==new['inputs'] and old['lock']==new['lock'] and len(old['lock']['decisions'])==15
    oldcode=(ROOT/'priority/original_evaluate.py').read_text().strip()
    newcode=(ROOT/'cohort/evaluate.py').read_text().strip()
    assert oldcode==newcode[:newcode.index('    # Fixed decisions.')]+newcode[newcode.index("    save(out/'bank_audit.json'"):]
    obj=make(RESULTS)
    file=RESULTS/'decisions.json'
    if '--write' in sys.argv:file.write_text(json.dumps(obj,indent=1)+'\n')
    assert obj==read(file)
    for x in obj['policies'][:9:2]:
        print(x['target'],x['minimum'],x['action'],[v['run'] for v in x['fold_J']])
    print('Counts',obj['priority_counts'],'Both evaluation sources, 15 training decisions and 12 policy examples verified.')
    subprocess.run([sys.executable,'-B',str(ROOT/'priority/verify.py')],check=True)
    s=subprocess.check_output([sys.executable,'-B',str(ROOT/'priority/units.py')],cwd=ROOT,text=True)
    assert s.splitlines()==(RESULTS/'units.txt').read_text().splitlines()
