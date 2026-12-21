"""Reconstruct Table S46 and the illustrative, post hoc decisions in S1.25.

The inputs are aggregate AUROC estimates and coded panel memberships. There
are no patient predictions here. No threshold in this example was fitted.
"""
import argparse
import csv
import json
from decimal import Decimal as D
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ORDER = ('start', 'run', 'rfe')
START_SEEDS = tuple(range(10001, 10006))
MARGIN = D('0.001')
GAIN = D('0.01')


def jaccard(a, b):
    a, b = set(a), set(b)
    assert len(a) == len(b) == 8
    return Fraction(len(a & b), len(a | b))


def repeat_agreement(audit, repeat):
    folds = [f for f in audit if f['repeat'] == repeat]
    assert sorted(f['fold'] for f in folds) == [1, 2, 3, 4, 5]
    out = {}
    for rule in ('start', 'rfe'):
        out[rule] = mean(jaccard(u['fixed'][rule], v['fixed'][rule])
                         for u, v in combinations(folds, 2))
    runs = [{b['first']: b['arms']['run'] for b in f['banks']
             if b['operator'] == 'single'} for f in folds]
    assert all(sorted(g) == list(range(10001, 10101, 5)) for g in runs)
    out['run'] = mean(jaccard(a[k], b[k]) for a, b in combinations(runs, 2) for k in a)
    return out


def level(value, minimum, margin=MARGIN):
    if margin < 0 or not 0 <= minimum <= 1 or not 0 <= value <= 1:
        raise ValueError('Check AUROC and margin')
    if value > minimum + margin:
        return 'pass'
    if value < minimum - margin:
        return 'fail'
    return 'hold'


def choose(values, repeats, minimum):
    status = {k: level(values[k], minimum) for k in ORDER}
    eligible = [k for k in ORDER if status[k] == 'pass']
    if not eligible:
        action = 'defer' if 'hold' in status.values() else 'redesign'
        return status, action, action
    # Equal means retain the first method in the declared order.
    def score(k):
        return mean(r[k] for r in repeats)
    chosen = max(eligible, key=score)
    if 'start' in eligible:
        eligible = [k for k in eligible if k == 'start' or
                    all(r[k] - r['start'] >= Fraction(GAIN) for r in repeats)]
    return status, chosen, max(eligible, key=score)


def reproduce(folder):
    rows = json.loads((folder / 'bank_audit.json').read_bytes())
    by_repeat = [repeat_agreement(rows, i) for i in [1, 2, 3]]
    cv = {k: mean(row[k] for row in by_repeat[:2]) for k in ORDER}
    agreements = dict(repeat_1=by_repeat[0], repeat_2=by_repeat[1],
                      cv=cv, hospital=by_repeat[2])
    with (folder / 'summary.csv').open(encoding='utf-8-sig', newline='') as file:
        source = {(x['design'], x['rule']): x for x in csv.DictReader(file)
                  if x['operator'] == 'single'}
    for design, scores in [('cv', cv), ('site', by_repeat[2])]:
        for k in ORDER:
            assert abs(float(scores[k]) - float(source[design, k]['fold_J'])) < 1e-10
    values = {k: D(source['cv', k]['auroc']) for k in ORDER}
    output = {}
    for group, row in agreements.items():
        output[group] = {k: float(row[k]) for k in ORDER}
        output[group]['rfe_minus_start'] = float(row['rfe']-row['start'])
    cases = {}
    for minimum in ('0.875','0.879','0.880'):
        status, preferred, guarded = choose(values, by_repeat[:2], D(minimum))
        cases[minimum] = dict(status=status, highest_mean=preferred, repeated_gain=guarded)
    return dict(agreement=output, auroc={k: str(v) for k, v in values.items()},
                margin=str(MARGIN), required_gain=str(GAIN), examples=cases,
                final_proposal_seeds=list(START_SEEDS))


def check(result):
    assert level(D('.876'), D('.875')) == level(D('.874'), D('.875')) == 'hold'
    assert level(D('.8739'), D('.875')) == 'fail'
    assert level(D('.8761'), D('.875')) == 'pass'
    for k, expected in zip(('repeat_1','repeat_2','cv','hospital'),
                           [('0.33706','0.33341','0.36706','0.03000'),
                            ('0.36317','0.33323','0.35944','-0.00373'),
                            ('0.35012','0.33332','0.36325','0.01313'),
                            ('0.40848','0.36623','0.37156','-0.03692')]):
        actual = result['agreement'][k]
        assert tuple(format(actual[f], '.5f') for f in ORDER+('rfe_minus_start',)) == expected
    for k, pair in [('0.875', ('rfe','start')), ('0.879', ('run','run')),
                    ('0.880', ('defer','defer'))]:
        case = result['examples'][k]
        assert (case['highest_mean'], case['repeated_gain']) == pair
    assert choose(dict.fromkeys(ORDER,D('.50')), [], D('.90'))[1] == 'redesign'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE/'results')
    parser.add_argument('--output', type=Path, help='Create a new JSON file')
    args = parser.parse_args()
    result = reproduce(args.results)
    check(result)
    if args.output:
        with args.output.open('x', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
            f.write('\n')
    print(json.dumps(result,indent=2))
