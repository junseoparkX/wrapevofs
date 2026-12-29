"""Shared fixed-size replication settings."""
from pathlib import Path
import argparse,sys,hashlib,json,os,platform,datetime
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from fractions import Fraction
for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[var]='1'
import numpy as np, pandas as pd
import scipy,sklearn
from scipy.stats import rankdata
from sklearn.feature_selection import f_classif,RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'software/src'),str(H.parent/'exchange_distance')]
from wrapevofs.adaptive import AdaptiveConfig,_mode,_evaluator,_lock
from wrapevofs.group_search import run_group_search
from wrapevofs.pareto import _frontier,_choices
from wrapevofs.selectors.swap_evolution import evolve_swaps
from two_swap import search
P=json.loads((H/'plan.json').read_bytes())
OPS=P['operators']
RULES=['run','mode','best','unique','start','rfe','screen']
SEEDS=P['first_seeds']
CONFIG=AdaptiveConfig(band_min=8,band_max=8,core_size=4,n_jobs=1)
def rf(trees,seed):
    return RandomForestClassifier(n_estimators=trees,random_state=seed,class_weight='balanced',
                      min_samples_leaf=2,max_depth=12,bootstrap=True,n_jobs=1)
def save(path,x):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def load_part(file):
    with np.load(file,allow_pickle=False) as npz:
        X=pd.DataFrame(npz['X'],columns=npz['names'].tolist())
        y=pd.Series(npz['y'])
        c=npz['centre']
    assert X.shape[0]==len(y) and X.columns.is_unique and not X.isna().any().any() and sorted(y.unique())==[0,1]
    assert set(c)==set(range(5))
    return X,y,c
def split(y,r,f,c):
    if r==3:return np.flatnonzero(c!=f-1),np.flatnonzero(c==f-1)
    k=StratifiedKFold(n_splits=5,shuffle=True,random_state=P['outer_splits'][r-1])
    return list(k.split(np.zeros(len(y)),y))[f-1]
def rank(x):
    return pd.DataFrame(rankdata(x.to_numpy(dtype=float),axis=1,method='average')/x.shape[1],columns=x.columns,index=x.index)
def inputs(file):
    return dict(data=sha(file),extension=sha(H/'centres.txt'),protocol=sha(H/'plan.json'),code=sha(H/'train.py'),design=sha(H/'design.py'),
                source={str(f.relative_to(H.parent)):sha(f) for f in [(H.parent/'exchange_distance/two_swap.py'),
                *(H.parent/'software/src/wrapevofs').rglob('*.py')]},
                python=platform.python_version(),sklearn=sklearn.__version__,pandas=pd.__version__,
                numpy=np.__version__,scipy=scipy.__version__)
def frozen(folder):
    return {p.name:sha(p) for p in sorted(folder.glob('decisions_*.json'))}

