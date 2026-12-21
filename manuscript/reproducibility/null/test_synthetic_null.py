"""Training fingerprints, independent streams, locks, and cross-draw statistics."""
from pathlib import Path
import csv
import json
from hashlib import sha256
from math import isclose,sqrt
from statistics import mean,stdev
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
RUN=HERE/"run"


def read(name):
    return json.loads((RUN/name).read_text(encoding="utf8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def table(name):
    with (RUN/name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def test_source_and_banks():
    cfg,report=read("plan.json"),read("validation.json")
    assert cfg["script"]==digest(HERE/"train_null.py")
    assert report["script"]==digest(HERE/"evaluate_null.py")
    assert report["conditions"]==report["distinct_test_draws"]==24
    assert cfg["plan"]["replicates"]==list(range(24))
    for file,h in {**read("locked.json"),**report["artifacts"]}.items():
        assert digest(RUN/file)==h
    assert [r["replicate"] for r in read("decisions.json")]==list(range(24))


def test_null_streams_and_training_only_ranks():
    assert read("validation.json")["conditions"]==24
    streams=set()
    for i,(b,d) in enumerate(zip(read("banks.json"),read("decisions.json"),strict=True)):
        assert i==b["replicate"]==d["replicate"]
        sx,sy=np.random.SeedSequence([20261211,48879,i,0]).spawn(2)
        tx,ty=np.random.SeedSequence([20261211,48879,i,1]).spawn(2)
        streams.update(ss.generate_state(8).tobytes() for ss in (sx,sy,tx,ty))
        x=np.random.default_rng(sx).standard_normal((240,1000))
        y=np.random.default_rng(sy).integers(0,2,size=240)
        assert sha256(x.tobytes()+y.tobytes()).hexdigest()==b["training_hash"]==d["training_hash"]
        # Binary one-way F order equals absolute point-biserial correlation order.
        z=x-x.mean(axis=0)
        ranking=np.argsort(-np.abs((y-y.mean())@z)/np.linalg.norm(z,axis=0),kind="stable")[:60]
        assert [f"x{j:04d}" for j in sorted(ranking)]==b["screen"]
        k=len(d["methods"]["adaptive"])
        assert 5<=k<=8 and d["methods"]["top_k"]==[f"x{j:04d}" for j in ranking[:k]]
        result=b["result"]
        assert d["methods"]["group_seed"]==result["seed"]["features"]
        winner=result["bank"][result["locks"]["regret_constrained_medoid"]]
        assert d["methods"]["adaptive"]==winner["features"]==result["selected_features"]
        assert max(c["score"] for c in result["bank"])-winner["score"]<=.01
    assert len(streams)==96


def test_draw_level_intervals():
    scores=table("scores.csv")
    assert [int(x["replicate"]) for x in scores]==list(range(24))
    assert all(x["adaptive_size"]==x["top_k_size"] for x in scores)
    intervals={r["contrast"]:r for r in table("summary.csv")}
    data={m:[float(x[m+"_auc"]) for x in scores] for m in ("adaptive","group_seed","top_k")}
    assert all(0<=v<=1 for values in data.values() for v in values)
    for m in ("group_seed","top_k"):
        data["adaptive_minus_"+m]=[x-y for x,y in zip(data["adaptive"],data[m])]
    data["adaptive_minus_chance"]=[x-.5 for x in data["adaptive"]]
    data["adaptive_lock_score"]=[float(x["adaptive_lock_score"]) for x in scores]
    assert data.keys()==intervals.keys()
    for name,values in data.items():
        record=intervals[name]
        assert int(record["n"])==24 and isclose(mean(values),float(record["mean"]),abs_tol=1e-14)
        expected=t.interval(.95,df=23,loc=mean(values),scale=stdev(values)/sqrt(24))
        np.testing.assert_allclose(expected,[float(record["lower"]),float(record["upper"])],atol=1e-13,rtol=0)
