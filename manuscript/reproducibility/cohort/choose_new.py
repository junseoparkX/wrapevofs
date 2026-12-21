"""Apply the S1.25 decision rule to a new two-repeat development study.

Each input row summarises five held-out folds for one complete
repeat and one declared seed set. No observations or estimators are read.
"""
import argparse
import csv
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean

from procedure import choose, ORDER, MARGIN, GAIN

FIELDS = ['repeat', 'set_id'] + [f'{key}_{metric}' for key in ORDER for metric in ('auroc', 'J')]


def assess(rows, target, sets, minimum, ranking):
    minimum = Decimal(minimum)
    if not minimum.is_finite() or not 0 <= minimum <= 1:
        raise ValueError('Minimum must be in [0, 1]')
    if ranking not in ('highest', 'guarded') or target not in ('mean', 'fixed'):
        raise ValueError('Unknown ranking or target')
    if not sets or len(set(sets)) != len(sets) or any(not k.strip() for k in sets):
        raise ValueError('Supply distinct planned set identifiers')
    if (target == 'fixed' and len(sets) != 1) or (target == 'mean' and len(sets) < 2):
        raise ValueError('Use one set for fixed or two or more for mean')
    records = {}
    for row in rows:
        if set(row) != set(FIELDS) or any(v is None or not v.strip() for v in row.values()):
            raise ValueError('Incomplete or unexpected columns')
        idx = (row['repeat'], row['set_id'])
        if idx in records:
            raise ValueError('Duplicate repeat and set')
        auc = {k: Decimal(row[k+'_auroc']) for k in ORDER}
        jac = {k: Fraction(row[k+'_J']) for k in ORDER}
        if any(not v.is_finite() or not 0 <= v <= 1 for v in auc.values()) or any(
                not 0 <= v <= 1 for v in jac.values()):
            raise ValueError('Each AUROC and Jaccard estimate must lie in [0, 1]')
        records[idx] = auc, jac
    repeats = ['1', '2']
    if set(records) != {(i, s) for i in repeats for s in sets}:
        raise ValueError('Need exactly the declared seed sets in both repeats')
    for i in repeats:
        for key in ('start', 'rfe'):
            for col in (0, 1):
                if len({records[i,s][col][key] for s in sets}) != 1:
                    raise ValueError('The fixed comparators must agree within each repeat')
    values = {k: mean(auc[k] for auc, _ in records.values()) for k in ORDER}
    agreement = [{k: mean(records[i,s][1][k] for s in sets) for k in ORDER} for i in repeats]
    status, highest, guarded = choose(values, agreement, minimum)
    return dict(source='Independent development summaries', target=target, sets=list(sets),
                minimum=str(minimum), margin=str(MARGIN), ranking=ranking,
                required_gain=str(GAIN) if ranking == 'guarded' else None,
                AUROC={k:str(v) for k,v in values.items()},
                J_by_repeat=[{k:str(v) for k,v in rep.items()} for rep in agreement],
                status=status, action=highest if ranking=='highest' else guarded)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', type=Path)
    p.add_argument('--target', required=True, choices=['mean','fixed'])
    p.add_argument('--sets', required=True, nargs='+')
    p.add_argument('--minimum', required=True)
    p.add_argument('--ranking', required=True, choices=['highest','guarded'])
    args=p.parse_args()
    with args.csv.open(encoding='utf-8-sig', newline='') as f:
        data=csv.DictReader(f)
        if not data.fieldnames or sorted(data.fieldnames)!=sorted(FIELDS):
            p.error('Expected columns '+','.join(FIELDS))
        print(json.dumps(assess(data,args.target,args.sets,args.minimum,args.ranking),indent=2))


if __name__ == '__main__':
    main()
