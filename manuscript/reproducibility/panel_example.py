"""Fit and save one synthetic panel before generating an independent test sample."""
from argparse import ArgumentParser
import csv,joblib
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from simulation import draw, forest, require, roc_auc_score, run_adaptive_search, screen
from wrapevofs.adaptive import AdaptiveConfig
from wrapevofs.group_search import GroupConfig, run_group_search


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


def example(out, rule):
    out.mkdir(exist_ok=True,parents=True)
    require(not any(out.iterdir()), "Choose an empty output folder.")
    policy = AdaptiveConfig if rule=="vote" else GroupConfig
    cfg = policy(band_min=5, band_max=8, regret_tolerance=.01, random_state=42)
    save(out/"plan.json",dict(scenario="additive",replicate=10,rule=rule,
         training_screen="ANOVA F top 60, stable sorting", config=asdict(cfg),
         final_trees=500, final_seed=51100))
    plan_hash = digest(out/"plan.json")
    x, y, _ = draw("additive", 10)
    training = screen(x, y)
    if rule=="start":
        grouped=run_group_search(training,y,config=cfg)
        panel=list(grouped.seed.features)
        evidence=dict(mode="start",candidates=[],panel_codes=[],eligible_runs=[],saved_runs={})
    else:
        model = run_adaptive_search(training, y, config=cfg)
        grouped = model.grouped
        winner = model.locks["regret_constrained_medoid"]
        panel = list(model.selected_features)
        require(panel == model.bank[winner]["features"], "Unexpected representative.")
        # Codes refer to the first run that produced the same unordered set.
        sets = [set(r["features"]) for r in model.bank]
        codes = [sets.index(v) for v in sets]
        best = max(r["score"] for r in model.bank)
        evidence = dict(mode=model.mode, candidates=list(model.bank), panel_codes=codes,
            multiplicities=[codes.count(code) for code in codes], saved_runs=model.locks,
            eligible_runs=[r["run_id"] for r in model.bank if best-r["score"]<=cfg.regret_tolerance])
        for i,j in enumerate(codes):
            require(model.bank[i]["score"]==model.bank[j]["score"] and model.bank[i]["folds"]==model.bank[j]["folds"],"Duplicate score mismatch.")
        evidence["rescoring_seed"]=cfg.locking_seed
        evidence["protected"]=list(grouped.metadata['core_features'])
    record = dict(scenario="additive", replicate=10, rule=rule, training_n=len(y),
                  original_columns=x.shape[1], screen=list(training),
                  representatives=list(grouped.grouping.representatives),
                  grouped_seed=list(grouped.seed.features),config=asdict(cfg), **evidence,
                  prediction_inputs="Only the listed raw variables in panel order, no profile transform.",
                  panel=panel, final_trees=500, final_seed=51100)
    save(out/"decision.json",record)
    with (out/"panel.csv").open("w",encoding="utf8",newline="") as fp:
        w=csv.writer(fp)
        w.writerow(["position","variable"])
        w.writerows(enumerate(panel,1))
    require(plan_hash == digest(out/"plan.json"), "Plan changed.")
    seal = {name:digest(out/name) for name in ["plan.json","decision.json","panel.csv"]}
    save(out/"locked.json",seal)
    final = forest(500,51100).fit(x[panel].to_numpy(), y)
    save(out/'transform.json',dict(input_order=list(x),screen=list(training),transform='identity',panel_order=panel))
    joblib.dump(final,out/'forest.joblib',compress=3)
    save(out/'model_record.json',{n:digest(out/n) for n in ['transform.json','forest.joblib','locked.json']})
    # The first test draw occurs only after feature choice and final fitting.
    z, target, _ = draw("additive", 10, test=True)
    require(seal == json.loads((out/"locked.json").read_bytes()) and
            all(digest(out/n)==h for n,h in seal.items()), "Decision changed.")
    score = roc_auc_score(target, final.predict_proba(z[panel].to_numpy())[:,1])
    save(out/"evaluation.json",dict(test_n=len(target),auroc=score,rule=rule,
                                     decision_sha256=seal["decision.json"]))
    print(rule, len(panel), "columns", panel, "AUROC", round(score,6))


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rule",choices=["start","vote"],default="vote")
    args=p.parse_args()
    example(args.out,args.rule)
