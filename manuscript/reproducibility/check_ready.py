"""Check the complete screen grid, worked targets and new-study adapter offline."""
import argparse
import csv
from decimal import Decimal as D
from itertools import product
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
for folder in ('cohort','priority'):
    sys.path.insert(0,str(ROOT/folder))
from choose_new import assess
from target import example

def check_banks(records):
    actual=[(r['operator'],r['repeat'],r['fold'],r['screen'],r['first']) for r in records]
    expected=set(product(('single','double'),(1,2),range(1,6),
                         ('svm_l1','xgboost','boruta_rf'),range(10001,10101,5)))
    if len(actual)!=len(expected) or set(actual)!=expected:
        raise ValueError('Incomplete, duplicate or unexpected TCGA banks. Check all three screens in every split.')
    return len(actual)

def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('Unexpected success')

def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--banks', type=Path, default=ROOT/'tcga_exchange/banks.json')
    args=parser.parse_args()
    banks=json.loads(args.banks.read_bytes())
    assert check_banks(banks)==1200
    reject(check_banks,[r for r in banks if r['screen']!='boruta_rf'])
    reject(check_banks,banks[:-1]+banks[:1])
    print('TCGA: 3 screens x 10 splits x 20 sets x 2 operators. Missing and duplicate records rejected.')
    for target,value,action in [('mean','0.880215','run'),('fixed','0.875466','redesign')]:
        result=example(target,'0.879','guarded')
        assert round(D(result['AUROC']['run']),6)==D(value) and result['action']==action
        print('TRANSBIG',target,value,action)
    with (ROOT/'cohort/example_summary.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    def mean_choice(items):
        return assess(items,'mean',['A','B'],'0.879','guarded')
    result=mean_choice(rows)
    assert result['action']=='run' and D(result['AUROC']['run'])==D('0.882')
    assert result['J_by_repeat'][1]['run']=='17/48'
    assert assess(rows[:2],'fixed',['A'],'0.879','highest')['action']=='redesign'
    for bound in ['0.878','0.880']:
        assert mean_choice([dict(r,run_auroc=bound) for r in rows])['action']=='defer'
    reject(mean_choice,rows[:-1])
    reject(mean_choice,rows+[rows[0]])
    reject(mean_choice,[dict(rows[0],start_auroc='0.1')]+rows[1:])
    reject(mean_choice,[dict(rows[0],run_J='1.1')]+rows[1:])
    reject(assess,rows,'fixed',['A'],'0.879','guarded')
    print('New-data example: both targets, hold boundaries, exact agreement and invalid summaries checked.')

if __name__=='__main__':
    main()
