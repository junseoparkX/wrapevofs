"""Fit one previously chosen procedure on development data only (Method S1.25).

No arguments accept test inputs. The default demonstration is artificial.
The procedure and proposal seeds are fixed before fitting. Store the output
privately. As with any pickled estimator, never load untrusted files.
"""
import argparse
import json
import platform
from pathlib import Path

import design as spec
from design import np, pd, rf, f_classif, RFE
from procedure import START_SEEDS
import joblib


def development(source):
    if source is None:
        rng = np.random.default_rng(8171)
        data = rng.normal(size=(120, 240))
        y = (data[:, 4] + data[:, 9] + rng.normal(size=120) > 0).astype(int)
        cols = ['probe_%04d' % j for j in range(data.shape[1])]
        return pd.DataFrame(data, columns=cols), pd.Series(y)
    with np.load(source, allow_pickle=False) as raw:
        keys = set(raw.files)
        if keys != {'X','names','y'}:
            raise ValueError('Supply only X, names and y for development samples')
        if raw['names'].dtype.kind != 'U' or raw['names'].ndim != 1:
            raise ValueError('Use unique Unicode probe IDs')
        x = pd.DataFrame(raw['X'], columns=raw['names'].tolist())
        labels = pd.Series(raw['y'])
    if (len(x) != len(labels) or x.shape[1] < 60 or not x.columns.is_unique or
            sorted(labels.unique()) != [0, 1] or labels.value_counts().min() < 5 or
            not np.isfinite(x.to_numpy(dtype=float)).all()):
        raise ValueError('Check dimensions, labels and finite expression values')
    return x, labels.astype(int)


def single(x, y, group):
    names = group.grouping.representatives
    lookup = {v:i for i,v in enumerate(names)}
    start = {lookup[v] for v in group.seed.features}
    keep = {lookup[v] for v in group.metadata['core_features']}
    drops = tuple(sorted(start - keep))
    additions = tuple(i for i in range(len(names)) if i not in start)
    if len(keep) != 4 or len(drops) != 4 or len(additions) < 4:
        raise ValueError('Fixed protocol infeasible. Return to development.')
    assess, _, _ = spec._evaluator(x, y, spec.CONFIG, group)
    masks = {}
    for i, seed in enumerate(START_SEEDS):
        visited = [group.seed]
        def value(pair):
            panel = (start - {pair[0]}) | {pair[1]}
            candidate = assess(panel)
            visited.append(candidate)
            return candidate.costs
        spec.evolve_swaps(drops, additions, value, population_size=4,
                          generations=3, random_state=seed)
        assert len({c.features for c in visited}) == 13
        frontier = spec._frontier(tuple(visited))
        masks[i] = spec._choices(frontier, frontier, None, .01)['band'].features
    bank, locks = spec._lock(x, y, masks, spec.CONFIG)
    which = int(locks['regret_constrained_medoid'])
    return list(bank[which]['features']), {
        'proposal_seeds':list(START_SEEDS), 'selected_index':which,
        'protected':list(group.metadata['core_features']),
        'panels':[list(b['features']) for b in bank],
        'mean_development_auroc':[float(b['score']) for b in bank],
        'search_seed':42, 'rescoring_seed':342, 'tolerance':0.01}


def fit(procedure, source, out, decision=None):
    if out.exists():
        raise FileExistsError('Choose a new output directory')
    if decision is not None:
        import sys
        sys.path.insert(0,str(spec.H.parent/'priority'))
        from target import validate
        procedure=validate(decision)
        if source is None or spec.sha(source)!=json.loads((spec.H/'results/audit.json').read_bytes())['inputs']['data']:
            raise ValueError('Use the exact TRANSBIG development matrix for the S46 example.')
        X,y,_=spec.load_part(source)
    else:
        X, y = development(source)
    raw_hash = spec.sha(source) if source else None
    x = spec.rank(X)
    use = x.loc[:,x.nunique()>1]
    if use.shape[1] < 60:
        raise ValueError('Fewer than 60 nonconstant probes')
    score = f_classif(use,y)[0]
    ix = np.argsort(-np.nan_to_num(score,nan=-np.inf),kind='stable')[:60]
    x = use.iloc[:,np.sort(ix)]
    audit = {}
    if procedure == 'rfe':
        rfe = RFE(rf(64,42), n_features_to_select=8,step=5).fit(x,y)
        selected = x.columns[rfe.support_].tolist()
    else:
        group = spec.run_group_search(x,y,config=spec.CONFIG)
        selected = list(group.seed.features)
        audit['start'] = selected
        if procedure == 'run':
            selected, extra = single(x,y,group)
            audit.update(extra)
    if len(set(selected)) != 8:
        raise ValueError('Cannot freeze the required eight probes')
    model = rf(500,51100).fit(x[selected],y)
    out.mkdir(parents=True)
    params = dict(procedure=procedure, development=raw_hash or 'synthetic 8171',
                  transform='row midranks divided by the full probe count',
                  full_input_order=list(X.columns), screen=list(x.columns),
                  panel_order=selected, audit=audit, classifier=model.get_params(),
                  python=platform.python_version(), sklearn=spec.sklearn.__version__,
                  numpy=np.__version__, scipy=spec.scipy.__version__, pandas=pd.__version__)
    if decision is not None:
        params['decision']=decision
        if procedure=='run' and audit['proposal_seeds']!=decision['proposal_seeds']:
            raise ValueError('Proposal schedule changed')
    spec.save(out/'protocol.json',params)
    joblib.dump(model, out/'forest.joblib', compress=3)
    if source and spec.sha(source) != raw_hash:
        raise RuntimeError('Development input changed during fitting')
    record = {k:spec.sha(out/k) for k in ('protocol.json','forest.joblib')}
    spec.save(out/'checksums.json', record)
    assert list(model.feature_names_in_) == selected
    print('Frozen', procedure, len(selected), 'probes. No test samples were read.')


if __name__ == '__main__':
    cmd = argparse.ArgumentParser(description=__doc__)
    mode=cmd.add_mutually_exclusive_group(required=True)
    mode.add_argument('--procedure', choices=['start','rfe','run'])
    mode.add_argument('--decision',type=Path,help='S46 only. Use the original input.npz with --development.')
    cmd.add_argument('--development', type=Path,
                     help='Private development-only NPZ. Omit for the synthetic example.')
    cmd.add_argument('--out', type=Path, required=True)
    args = cmd.parse_args()
    fit(args.procedure, args.development, args.out, json.loads(args.decision.read_bytes()) if args.decision else None)
