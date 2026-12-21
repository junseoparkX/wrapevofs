"""Check the decisions, overlaps and paired AUROC intervals from aggregate records."""
from pathlib import Path
from collections import Counter
from fractions import Fraction
from itertools import product
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SCREENS = ['svm_l1', 'xgboost', 'boruta_rf']
RULES = ['run', 'best', 'unique', 'mode', 'start']
CONTROLS = ['group', 'raw_same_k', 'raw_native', 'group8', 'raw8', 'before', 'after']
SEEDS = list(range(10001, 10100, 5))
KEY = ['repeat','fold','screen','first']


def read(name):
    return pd.read_csv(ROOT/(name + '.csv'), float_precision='round_trip')


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)


def choose(b):
    p, s, d, k = (b[q] for q in ('panel','scores','distance','k'))
    ix = range(5)
    assert len(p) == len(s) == len(d) == 5 and all(0 <= v <= 1 for v in s)
    for i,j in product(ix,repeat=2):
        assert d[i][j] == d[j][i] and d[i][j] in (0,1,2)
        assert (p[i]==p[j]) == (d[i][j]==0) == (s[i]==s[j])
        assert p[i] == p.index(p[i])
    eligible = [i for i in ix if max(s)-s[i] <= .01]
    distinct = sorted(set(p[i] for i in eligible))
    votes = Counter(p[i] for i in eligible)
    def pick(criterion):
        return max(distinct, key=lambda i: (criterion(i), s[i]))
    # Adding self-similarity increases each sum by the same constant.
    def similarity(i, others):
        return sum(Fraction(k-d[i][j], k+d[i][j]) for j in others)
    def index(i):
        return 2*(k+1)*votes[i] + k*sum(d[i][j]==1 for j in eligible)
    winner = pick(lambda i: similarity(i,eligible))
    best = pick(lambda i: s[i])
    unique = pick(lambda i: similarity(i,distinct))
    mode = pick(lambda i: votes[i])
    intersection = pick(lambda i: sum(k-d[i][j] for j in eligible))
    assert winner == pick(index)
    a = b['selection']
    assert all(a[key]==v for key,v in dict(run=winner,best=best,unique=unique,mode=mode).items())
    assert a['start'] in set(p) | {5} and b['legacy'] in p
    category = ('single' if len(votes)==1 else 'no_duplicates'
                if len(votes)==len(eligible) else 'eligible_duplicates')
    return dict(change=winner!=best, diff_unique=winner!=unique,
                restored=winner!=best and unique==best, diff_mode=winner!=mode,
                diff_intersection=winner!=intersection, diff_start=winner!=a['start'],
                diff_exact=winner!=b['legacy'], eligible_panels=len(votes),
                eligible_runs=len(eligible), distinct=len(set(p)),
                nonmodal=votes[winner]<max(votes.values()), category=category,
                all_identical=len(set(p))==1, banks=1)


def decisions():
    banks = json.loads((ROOT/'choices.json').read_bytes())
    rows = pd.DataFrame([{**{k:b[k] for k in KEY}, **choose(b)} for b in banks])
    expected = set(product([1,2],range(1,6),SCREENS,[42,*SEEDS]))
    assert len(rows)==630 and set(rows[KEY].itertuples(index=False,name=None))==expected
    assert not rows.loc[rows['first']==42,'diff_exact'].any()
    more = rows[rows['first']!=42]
    reference = read('fixed_decisions').set_index(KEY).sort_index()
    close(more.set_index(KEY).sort_index()[reference.columns].astype(int),reference)
    expected = read('opportunities').set_index('category').sort_index()
    close(more.groupby('category')[expected.columns].sum(), expected)
    assert more.nonmodal.sum() == 1
    print('Original 30 and additional 600 choices verified. Additional tallies:')
    print(more[['change','diff_unique','restored','diff_mode','diff_intersection',
                'nonmodal','diff_exact']].sum().to_string())


def compare():
    counts = read('overlaps')
    assert not counts.duplicated(['comparison','repeat','screen','fixed','arm','left','right']).any()
    assert (counts.left<counts.right).all()
    assert ((counts.intersection>=0) & (counts.union>=counts.intersection) & (counts.union>0)).all()
    counts['J'] = counts.intersection/counts.union
    counts['same'] = counts.intersection==counts.union
    seed = counts[counts.comparison=='seed']
    folds = counts[counts.comparison=='fold']
    assert len(seed)==28500 and len(folds)==6720
    keys = ['repeat','screen','fixed','arm']
    assert seed.groupby(keys).size().eq(190).all() and folds.groupby(keys).size().eq(10).all()
    fold = folds.groupby(keys).J.mean()
    repeated = seed.groupby(keys)[['J','same']].mean()
    for row in read('fixed_repeatability').itertuples():
        close(repeated.loc[row.repeat,row.screen,row.fold,'run'].values, [row.seed_J,row.exact_match])
    table = read('corrected_screens').set_index(['repeat','screen','first','rule'])
    group = read('group_by_foldset').set_index(['repeat','screen','arm'])
    summary = read('corrected_summary').set_index(['screen','rule'])
    assert len(table)==630 and len(group)==42 and len(summary)==20
    archive = np.load(ROOT/'draws.npz',allow_pickle=False)
    data = {key:archive[key] for key in archive.files}
    assert len(data)==102 and all(z.shape==(2001,) and np.isfinite(z).all() for z in data.values())
    for (r,b,s,m),row in table.iterrows():
        close(fold.loc[r,b,s,m],row.fold_J)
        if s==42:
            close(data[f'original_{r}_{b}_{m}'][0],row.auroc)
    for (r,b,m),row in group.iterrows():
        close(fold.loc[r,b,0,m],row.fold_J)
        close(data[f'control_{r}_{b}_{m}'][0],row.AUROC)
    ctrl = read('group_summary').set_index('arm').sort_index()
    close(group.groupby('arm').mean()[ctrl.columns], ctrl)

    def cells(screen):
        return list(product([1,2],SCREENS if screen=='all' else [screen]))
    def auc(screen,m,prefix=''):
        return np.mean([data[f'{prefix}{r}_{b}_{m}'] for r,b in cells(screen)],axis=0)
    def schedule(screen,m):
        return np.mean([[table.loc[(r,b,s,m),'auroc'] for r,b in cells(screen)] for s in SEEDS],axis=1)
    def ci(delta):
        return [delta[0], *np.quantile(delta[1:],[.025,.975])]

    for (screen,m),row in summary.iterrows():
        v = auc(screen,m)
        delta = auc(screen,'run')-v
        means = schedule(screen,m)
        diffs = schedule(screen,'run')-means
        a = seed[seed.arm==m]
        f = folds[(folds.arm==m)&(folds.fixed.isin(SEEDS))]
        if screen!='all':
            a,f = a[a.screen==screen],f[f.screen==screen]
        close([a.J.mean(),a.same.mean(),f.J.mean(),v[0],means.mean(),means.min(),means.max()],
              [row.seed_J,row.exact_match,row.fold_J,row.auroc,row.auroc,row.min_auc,row.max_auc])
        close(ci(delta),[row.run_minus,row.low,row.high])
        close([diffs.min(),diffs.max(),sum(diffs>1e-12),sum(diffs< -1e-12)],
              [row.min_diff,row.max_diff,row.positive,row.negative])
    for row in read('group_contrasts').itertuples():
        def control(m):
            return auc(row.screen,m,'control_')
        def jf(m):
            return np.mean([fold.loc[r,b,0,m] for r,b in cells(row.screen)])
        close(ci(control(row.first)-control(row.second)),[row.delta,row.low,row.high])
        close(jf(row.first)-jf(row.second),row.delta_J)
    print('Checked 28,500 seed pairs, 6,720 fold pairs, 20 corrected summaries and 16 paired controls.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions.')
    decisions()
    compare()
