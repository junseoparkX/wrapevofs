"""Test all frozen synthetic null panels. No selection or parameter changes."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from train_null import HERE,PLAN,FILES,base,check,fingerprint,generate,inputs,np,pd,read,replay,save,sha
from scipy.stats import t


def evaluate(row):
    rep=row["replicate"]
    x,y=generate(rep,0)
    check(row["training_hash"]==fingerprint(x,y),"training input")
    fitted={}
    for m,features in row["methods"].items():
        key=tuple(features)
        if key not in fitted:
            fitted[key]=base.forest(PLAN["final_trees"],PLAN["final_seed"]).fit(x[features].to_numpy(),y)
    xt,yt=generate(rep,1)
    check(set(x.columns)==set(xt.columns) and not np.array_equal(x.to_numpy(),xt.to_numpy()[:len(x)])
          and not np.array_equal(y.to_numpy(),yt.to_numpy()[:len(y)]),"partition overlap")
    result=dict(replicate=rep,mode=row["mode"],adaptive_lock_score=row["adaptive_lock_score"],
                same_as_seed=set(row["methods"]["adaptive"])==set(row["methods"]["group_seed"]))
    for m,features in row["methods"].items():
        p=fitted[tuple(features)].predict_proba(xt[features].to_numpy())[:,1]
        result[m+"_size"]=len(features)
        result[m+"_auc"]=float(base.roc_auc_score(yt,p))
    return result,fingerprint(xt,yt)


def summary(scores):
    def stats(label,values):
        values=np.asarray(values,dtype=float)
        n=values.size
        avg=values.mean()
        sd=values.std(ddof=1)
        half=t.ppf(.975,n-1)*sd/np.sqrt(n)
        return dict(contrast=label,n=n,mean=avg,sd=sd,standard_error=sd/np.sqrt(n),
                    lower=avg-half,upper=avg+half)
    entries=[]
    for method in PLAN["methods"]:
        a=scores[method+"_auc"]
        entries.append(stats(method,a))
    for ref in ("group_seed","top_k"):
        entries.append(stats("adaptive_minus_"+ref,scores.adaptive_auc-scores[ref+"_auc"]))
    entries.append(stats("adaptive_minus_chance",scores.adaptive_auc-.5))
    entries.append(stats("adaptive_lock_score",scores.adaptive_lock_score))
    return pd.DataFrame(entries)


def verify(out):
    check(read(out/"locked.json")=={name:sha(out/name) for name in FILES},"training lock")
    check(read(out/"plan.json")==inputs(),"input provenance")
    banks=read(out/"banks.json")
    check([r["replicate"] for r in banks]==PLAN["replicates"],"draw inventory")
    panels=[replay(b) for b in banks]
    check(panels==read(out/"decisions.json"),"selection drift")
    return panels


def run(out,workers):
    check(1<=workers<=5,"worker count")
    lock=sha(out/"locked.json")
    rows=verify(out)
    print("Verified all 24 locks. Generating independent tests after training fits.",flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        evaluated=list(pool.map(evaluate,rows))
    outputs,hashes=zip(*evaluated)
    check(len(set(hashes))==24 and sha(out/"locked.json")==lock and verify(out)==rows,"audit")
    scores=pd.DataFrame(outputs)
    scores.to_csv(out/"scores.csv",index=False)
    means=summary(scores)
    means.to_csv(out/"summary.csv",index=False)
    save(out/"validation.json",dict(script=sha(Path(__file__)),conditions=len(rows),distinct_test_draws=len(set(hashes)),
        artifacts={n:sha(out/n) for n in ("scores.csv","summary.csv","locked.json")}))
    print(means.to_string(index=False))
    print(scores["mode"].value_counts().to_string())
    print("Adaptive mean size",scores.adaptive_size.mean(),"seed mean size",scores.group_seed_size.mean(),
          "same choices",scores.same_as_seed.sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"run")
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    run(args.out,args.workers)
