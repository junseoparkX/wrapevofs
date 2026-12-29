"""Additional matched-budget TCGA search. Run in the controlled S1.22 archive.

Set WRAPEVOFS_SINGLE_ARCHIVE and WRAPEVOFS_OUTPUT to the approved input
and fresh private output directories. Public verification uses check_exchange.py.
"""
from pathlib import Path
import sys, os, importlib.util
if not __debug__:
    raise RuntimeError("Enable assertions for this audit.")
if not all(os.environ.get(k) for k in ("WRAPEVOFS_SINGLE_ARCHIVE","WRAPEVOFS_OUTPUT")):
    raise RuntimeError("Set WRAPEVOFS_SINGLE_ARCHIVE and WRAPEVOFS_OUTPUT. See README.md.")
HERE = Path(os.environ["WRAPEVOFS_OUTPUT"]).resolve()
PRIOR = Path(os.environ["WRAPEVOFS_SINGLE_ARCHIVE"]).resolve(strict=True)
if HERE in (PRIOR, Path.cwd(), Path(__file__).resolve().parent):
    raise RuntimeError("Use a separate, private output directory.")
sys.path.insert(0,str(Path.cwd()))
from group import *
import choose as old
from landscape import restore, _evaluator
from wrapevofs import score_candidate_feature_sets, LockingConfig
import two_swap as op
from fractions import Fraction
from collections import Counter
fix=PRIOR/'patched_src/wrapevofs/locking.py'
assert sha(fix)=='b950a127dda93a83c854073da9c7bb82e5333dbd6c5cb037c0615bae217f1fb0'
spec=importlib.util.spec_from_file_location('locking_fraction',fix)
patched=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=patched
spec.loader.exec_module(patched)
FIRST=[42]+list(range(10001,10101,5))
RULES=['run','mode','best','unique','start']
PROTOCOL=dict(analysis='Post hoc, paired by fixed training condition and seed schedule. Prior single frozen evaluations are available. No new outer scoring until decisions sealed. No tuning or cohort-level independence claim.',
 design='TCGA: 2 repeats x 5 folds x 3 fixed screens capped at 100. Same grouped start, four protected features, identical size, original GA operators and rescoring. Full NSGA-II, 4 x 3, 12 distinct proposals per run. Single exchange or simultaneous double exchange, plus unchanged start. 20 disjoint schedules of five runs per condition. Reuse corrected single arms. Archived seeds 42 to 46 validate original trajectories and are excluded from summaries. Same seed labels do not force the same search paths.',
 seeds=FIRST, rules=RULES, eligibility='Within 0.01 development AUROC of maximum. 64 trees, 3 folds, seed 342. Exact Jaccard, higher score, smaller set, mask hash. Mode breaks frequency ties by score. Identical masks retain multiplicity except in unique.',
 primary='Within each operator, run voting minus eligible mode in mean replacements (union minus intersection divided by two) across 190 schedule pairs per fixed condition, averaged over the 30 conditions. Descriptive paired differences.',
 secondary='Contrast double minus single for each rule. Compare voting with highest score and one vote per panel. Report mean exact agreement, mean Jaccard across 190 pairs, fold Jaccard over 10 pairs by repeat/screen/schedule, number of switches and frequencies. 500-tree forest OOF AUROC pooled within repeat, screen and schedule. Pair participant indices within class, average over repeat/screen/schedule, use 2000 shared draws for nominal 95% percentile intervals conditional on fits.')
P=HERE/'private'
def record(i): return P/f'train{i}.json'
def provenance():
    assert old.fingerprint()==read('choice_inputs.json')
    check('.',read('choice_lock.json')['records'])
    seal=read('two/selection.json')
    assert seal['protocol']==sha('two/protocol.json')
    check('.',seal['records'])
    for p,h in read('two/protocol.json')['hashes'].items(): assert sha(p)==h
    check(PRIOR/'control_private',read(PRIOR/'control_lock.json')['files'])
    return dict(plan=PROTOCOL,code=sha(__file__),tie_fix=sha(fix),clock=sha(PRIOR/'control_lock.json'),
                archive={n:sha(n) for n in ['choice_inputs.json','two/protocol.json','two/selection.json','design.json','two_swap.py']})
def choose(x,masks,scores,start):
    panels=[frozenset(t) for t in masks]
    cand=[patched.LockingCandidate(j,list(t),scores[j],candidate_universe=tuple(x.columns)) for j,t in enumerate(masks)]
    conf=LockingConfig(enabled=True,strategy='regret_constrained_medoid',regret_tolerance=.01,cv_folds=3,random_state=342,locking_metric='macro_ovr_auroc')
    result=patched.lock_representative_run(cand,conf)
    hashes={int(a.run_id):a.stable_mask_hash for a in result.candidate_audit.itertuples()}
    legal=[j for j in range(5) if max(scores)-scores[j]<=.01]
    counts=Counter(panels.index(panels[j]) for j in legal)
    def rank(j): return (-scores[j],len(masks[j]),hashes[j])
    def jacc(j,peers):
        return sum(Fraction(len(panels[j]&panels[l]),len(panels[j]|panels[l])) for l in peers)
    run=min(counts,key=lambda j:(-jacc(j,legal),rank(j)))
    assert panels[run]==panels[result.selected_run_id]
    sel=dict(run=run,mode=min(counts,key=lambda j:(-counts[j],rank(j))),best=min(counts,key=rank),
             unique=min(counts,key=lambda j:(-jacc(j,counts),rank(j))))
    choices={r:list(masks[j]) for r,j in sel.items()}
    choices['start']=list(start)
    return choices
def train(i):
    meta=sha(HERE/'protocol.json')
    if record(i).exists():
        assert read(record(i))['design']==meta
        return 'validated'
    x,y=data(i,100);k=x.shape[1]
    g,origin,d,a=restore(i,k)
    prior=read(PRIOR/'control_private'/f'c{i}.json')
    ref=read(f'two/s{i}_{k}.json')['detail']['4x3_double_ga']
    assess,cache,_=_evaluator(x,y,cfg,g)
    seen={}
    def callback(key):
        if key not in seen:
            removed,added=key
            ix=(origin-set(removed))|set(added)
            assert len(ix)==len(origin) and len(origin-ix)==2
            seen[key]=assess(ix)
        return seen[key].costs
    masks=[]
    paths=[]
    for first in FIRST:
        bank=[]
        for j in range(5):
            moves,_=op.search(d,a,callback,4,3,first+j,'double',False)
            assert len(moves)==len(set(moves))==12
            choice=old.winner([g.seed]+[seen[m] for m in moves])
            if first==42:
                assert json.loads(json.dumps(moves))==ref['visits'][j]
                assert list(choice.features)==ref['bank'][j]['features']
            bank.append(tuple(choice.features));paths.append(moves)
        masks.append(bank)
    pool=dict(enumerate(dict.fromkeys(t for bank in masks for t in bank)))
    scored=score_candidate_feature_sets(x,y,pool,cv_folds=3,random_state=342,locking_metric='macro_ovr_auroc',
             run_seeds={j:342 for j in pool},n_jobs=1,rf_params=dict(n_estimators=64,class_weight='balanced',max_depth=12,min_samples_leaf=2,bootstrap=True))
    lock={pool[c.run_id]:c.locking_score for c in scored}
    rows=[]
    for ix,(first,bank) in enumerate(zip(FIRST,masks)):
        single=prior['rows'][ix]
        assert single['first']==first and single['decisions']['start']==list(g.seed.features)
        opts=choose(x,single['masks'],single['scores'],g.seed.features)
        assert opts==dict(single['decisions'],run=single['corrected'])
        scores=[lock[t] for t in bank]
        choices=choose(x,bank,scores,g.seed.features)
        if first==42:
            assert max(abs(s-q['score']) for s,q in zip(scores,ref['bank']))<1e-12
            assert choices['run']==ref['bank'][ref['who']]['features']
        for name,m in choices.items():
            assert len(m)==len(origin) and set(g.metadata['core_features'])<=set(m)
            assert len(set(m)-set(g.seed.features)) in (0,2)
        rows.append(dict(first=first,masks=bank,scores=scores,selection=choices,single=opts))
    assert len(cache)-len(g.seeds)==len(seen)
    save(record(i),dict(design=meta,key=keys[i],rows=rows,paths=paths,nfit=len(seen),nlock=len(pool)))
    return len(seen),len(pool)
if __name__=='__main__':
    P.mkdir(mode=0o700, parents=True, exist_ok=True)
    inputs=provenance()
    freeze(HERE/'protocol.json',inputs)
    print(now(),'TRAINING START',sha(HERE/'protocol.json'),flush=True)
    if not (HERE/'decision_lock.json').exists():
        batch(list(range(30)),train,int(sys.argv[1]))
    assert inputs==provenance()
    freeze(HERE/'decision_lock.json',dict(inputs=sha(HERE/'protocol.json'),files={record(i).name:sha(record(i)) for i in range(30)}))
    print(now(),'DECISIONS SEALED',sha(HERE/'decision_lock.json'),flush=True)

