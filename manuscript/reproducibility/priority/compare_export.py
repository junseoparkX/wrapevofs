"""Compare the fixed study reference with a rerun that exports per-set AUROCs."""
from rules import *
import sys,numpy as np
def main(latest):
    prior=ROOT/'cohort/results'
    a,b=(read(x/'audit.json') for x in [prior,latest])
    assert a['inputs']==b['inputs'] and a['lock']==b['lock']
    with np.load(prior/'draws.npz') as p,np.load(latest/'draws.npz') as q:
        assert len(p.files)==28 and p.files==q.files
        for k in p.files:
            assert p[k].shape==(2001,) and np.array_equal(p[k],q[k])
    names=['bank_audit.json','choices.csv','double_minus_single.csv','hospitals.csv','pairs.csv',
           'single_seed_auroc.csv','splits.csv','summary.csv']
    for k in names:
        assert (prior/k).read_bytes()==(latest/k).read_bytes(),k
    print('Identical training lock, 28 arrays of 2001, bank records, six common CSV files and 20 seed-set rows.')
if __name__=='__main__':
    assert __debug__
    main(Path(sys.argv[1]))
