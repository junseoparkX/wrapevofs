# Start priority, the decision target and the follow-up unit

Run from WrapEvoFS_review with Python 3.12, assertions enabled and the parent requirements installed. All files under priority/results are aggregate scores, anonymised choices, development records or sensitivity summaries.

    python -B priority/check.py
    python -B priority/demo.py ../synthetic_pair

The check verifies sources for both TRANSBIG execution records, reconstructs decisions and Table S49 from coded banks and paired arrays, and checks the Hatzis and screen calculations. The example runs panel_example.py on the same artificial inputs for start and vote. It checks duplicate fold scores and the common start. Inspect decision.json, transform.json, model_record.json and the local forest in the two new directories. Keep fitted models private and load only trusted objects.

## Which path to run

* The earlier WrapEvoPipeline.run_full accepts the pipeline inputs and configuration, uses RFECV to set a target and returns a pipeline result. Its historical seeds and scoring conventions depend on the study. Preserve the study configuration.
* For an already screened training matrix and labels, run_group_search supplies the grouped initial panel. run_adaptive_search uses the automatic policy with the same grouping step. The main study used proposal seeds 42–46, with fold and forest seed 342 for shared rescoring. The fixed-size single branch protects four representatives and the expansion branch protects two. For a direct call to score_candidate_feature_sets set all run_seeds to the same forest seed. Record the screen, group ranking, branch, panel order, votes and classifier.
* In TRANSBIG, cohort/train.py uses within-sample ranks, a 60-probe training screen, eight ordered probes and four protected positions. Single and double are specified separately. Neither is a replay of the automatic policy. cohort/freeze.py implements the final single-exchange example with the initial panel and RF-RFE as alternatives.

## Worked decision

Fix the target, minimum, margin, ranking and fitting seeds before assessing a new development dataset. These specific options replay the retrospective TRANSBIG estimates only. The three original procedures are start, run voting and eight-probe RF-RFE. The exploratory priority rule is outside this choice set. The files below must be new.

    python -B priority/target.py --target mean --minimum 0.879 --ranking guarded --out ../mean.json
    python -B priority/target.py --target fixed --minimum 0.879 --ranking guarded --out ../fixed.json

Use the exact public development matrix prepared by cohort/README.md in the original environment. D denotes the private directory from those instructions. Keep all samples for an independent test separate.

    python -B cohort/freeze.py --decision ../mean.json --development "$D/cohort/input.npz" --out "$D/mean_fit"

The decision includes the 20-set or one-set target, thresholds, agreement by repeat, AUROCs, ranking and seeds. Both targets retain 10001–10005 for voting. The mean action refits on all development rows. The fixed action is redesign. Substituting ../fixed.json must refuse to fit. Changing an action or the seeds is also rejected. At 0.880 the mean action is defer. At 0.875 highest selects RF-RFE and guarded keeps the start. No result selects the most successful seed set. The final model has no independent score here. For another study, use fresh estimates and a separate protocol. The --procedure switch in freeze.py is a standalone fitting example and does not read S46 decisions.

## Score reconstruction

Methods M, P, J and V correspond to mode, priority, overlap and run. P chooses the start only if it is among the eligible modes, otherwise M. J resolves modal ties by total Jaccard over all eligible runs then score. V ranks all eligible candidates by the same two keys. The first equal panel has a zero-based code. A missing start is −1. Each post hoc score replay writes an arm plan before scoring. Earlier results were available. The full start is an additional control independent of eligibility.

The offline calculation uses the row of observed AUROCs at index zero and the same 2,000 stratified participant draws at indices 1 through 2000. The intervals concern paired differences conditional on fitted predictions. Files ending in plan.json within priority/results describe arm selection only. They contain no participant IDs or predictions. Use priority/verify.py for the numerical checks alone and priority/units.py for Table S50.

## Optional model replay

Use a new output directory for each replay. Follow cohort/README.md to prepare the matrix and sealed training decisions. The training replay checks each of the 300 single-exchange banks before exporting start identity.

    python -B priority/recover.py --data "$D/cohort/input.npz" --archive "$D/work" --out "$D/priority" --workers 8
    python -B priority/score_transbig.py --data "$D/cohort/input.npz" --private "$D/work" --out "$D/priority" --workers 8

TCGA refitting additionally requires the authorised study archive. From the controlled evaluation directory containing evaluate_caps.py, the participant partitions, test archive and locks, set REV to the absolute path of WrapEvoFS_review and T to the controlled exchange archive with protocol.json, decision_lock.json and private/train0.json through train29.json.

    python -B "$REV/priority/score_tcga.py" --archive "$T" --out "$D/priority" --workers 8
    python -B "$REV/priority/verify.py" --folder "$D/priority" --write

The two stages verify the recorded votes, frequency selections and grouped start for all 2,001 values per rule and design against the distributed reference. The membership replay works without the private matrices.

## TRANSBIG evaluation records

The original_evaluate.py file is the preserved source of cohort/results/audit.json. Its imports assume execution from the cohort directory. The current cohort/evaluate.py adds single_seed_auroc.csv to the same evaluation, documented in priority/results/seed_export_audit.json. The 15 training decisions and inputs match. Only the seed-specific CSV export and a trailing blank line differ in the scripts. For an exact comparison of a rerun using those same sealed files, pass its evaluation directory to python -B priority/compare_export.py. A new training run can produce different timestamps in the lock. The distributed check requires no private inputs.

## Target definition

Use a mean over planned sets to evaluate repeated operation with fresh proposals. Use a fixed target to evaluate one specified set. Record that choice, the ranking and the fitting seeds before assessing performance. At 0.879 the illustrative pass boundary is 0.880. The mean clears it by 0.000215, which allows refitting for independent validation. Under set 1 all three procedures fail. Redesign without replacing the seeds. For new summaries see cohort/choose_new.py and the root README.
