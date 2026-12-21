"""Generate only training observations for the no-signal study. Freeze all decisions."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import platform
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import simulation as base
from simulation import np,pd
import json
def read(path):
    return json.loads(path.read_bytes())
def save(path,obj):
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)
def sha(path):
    return sha256(path.read_bytes()).hexdigest()
import scipy
import sklearn
from wrapevofs.adaptive import AdaptiveConfig,run_adaptive_search
from wrapevofs.config import LockingConfig
from wrapevofs.locking import LockingCandidate,lock_representative_run

PLAN=dict(replicates=list(range(24)),train=240,test=600,p=1000,screen=60,
    rng=[20261211,48879],distribution="Independent standard normals and independent Bernoulli(0.5) labels",
    streams="SeedSequence([20261211,48879,replicate,partition]).spawn(2), X and y separately. Train 0, test 1.",
    methods=["adaptive","group_seed","top_k"],primary="adaptive",
    scoring="Independent test AUROC. Two-sided 95% t intervals over 24 independent draws for means and paired differences.",
    final_seed=51100,final_trees=500,config=asdict(AdaptiveConfig()))
LOCK="regret_constrained_medoid"
FILES=("plan.json","banks.json","decisions.json")


def check(value,msg):
    if not value:
        raise ValueError(msg)


def inputs():
    modules=("adaptive.py","group_search.py","consensus.py","pareto.py","locking.py","config.py","_scoring.py",
             "selectors/nsga2.py","selectors/grouping.py","selectors/consensus.py",
             "selectors/stability.py","selectors/swap_evolution.py")
    return dict(plan=PLAN,script=sha(Path(__file__)),base=sha(Path(base.__file__)),
                modules={m:sha(HERE.parent/"software/src/wrapevofs"/m) for m in modules},
                versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                              sklearn=sklearn.__version__,scipy=scipy.__version__))


def generate(rep,partition):
    check(rep in PLAN["replicates"] and partition in (0,1),"stream identifier")
    sx,sy=np.random.SeedSequence([*PLAN["rng"],rep,partition]).spawn(2)
    n=PLAN["test" if partition else "train"]
    x=pd.DataFrame(np.random.default_rng(sx).standard_normal((n,PLAN["p"])),
                   columns=[f"x{i:04d}" for i in range(PLAN["p"])])
    y=pd.Series(np.random.default_rng(sy).integers(0,2,size=n),name="target")
    check(y.nunique()==2,"missing class")
    return x,y


def fingerprint(x,y):
    return sha256(x.to_numpy().tobytes()+y.to_numpy().tobytes()).hexdigest()


def fit(rep):
    x,y=generate(rep,0)
    screen=base.screen(x,y)
    result=run_adaptive_search(screen,y).to_dict()
    return dict(replicate=rep,training_hash=fingerprint(x,y),screen=list(screen),result=result)


def replay(row):
    x,y=generate(row["replicate"],0)
    check(fingerprint(x,y)==row["training_hash"],"training draw")
    scores=base.f_classif(x,y)[0]
    order=np.argsort(-scores,kind="stable")[:PLAN["screen"]]
    screen=list(x.columns[np.sort(order)])
    result=row["result"]
    check(screen==row["screen"] and result["config"]==PLAN["config"],"training screen")
    bank=result["bank"]
    candidates=[]
    for i,c in enumerate(bank):
        check(c["run_id"]==i and c["seed"]==42+i and len(c["folds"])==3 and
              abs(c["score"]-np.mean(c["folds"]))<1e-12,"development scores")
        candidates.append(LockingCandidate(i,c["features"],c["score"],c["folds"],candidate_universe=screen))
    locked=lock_representative_run(candidates,LockingConfig(enabled=True,strategy=LOCK,
        cv_folds=3,random_state=342,locking_metric="macro_ovr_auroc",regret_tolerance=.01))
    check(len(bank)==5 and locked.selected_run_id==result["locks"][LOCK],"bank lock")
    selected=bank[locked.selected_run_id]
    check(selected["features"]==result["selected_features"],"final adaptive panel")
    top=base.f_classif(x[screen],y)[0]
    chosen=dict(adaptive=selected["features"],group_seed=result["seed"]["features"],
                top_k=x[screen].columns[np.argsort(-top,kind="stable")[:len(selected["features"])]].tolist())
    check(all(5<=len(m)==len(set(m))<=8 and set(m)<=set(screen) for m in chosen.values()),"panel integrity")
    return dict(replicate=row["replicate"],training_hash=row["training_hash"],methods=chosen,
                mode=result["mode"],adaptive_lock_score=selected["score"])


def train(out,workers):
    check(1<=workers<=5 and (not out.exists() or not any(out.iterdir())),"worker count or nonempty destination")
    out.mkdir(parents=True,exist_ok=True)
    before=inputs()
    save(out/"plan.json",before)
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(fit,PLAN["replicates"]):
            rows.append(row)
            print(f"Training {len(rows)}/24",flush=True)
    save(out/"banks.json",rows)
    decisions=[replay(row) for row in rows]
    check(len(set(d["training_hash"] for d in decisions))==24 and before==inputs(),"input integrity")
    save(out/"decisions.json",decisions)
    save(out/"locked.json",{name:sha(out/name) for name in FILES})
    print("All training decisions frozen before test generation.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"run")
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    train(args.out,args.workers)
