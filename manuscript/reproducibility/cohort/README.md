# Repeating selection in GSE7390

This is a separate, fixed-size comparison in TRANSBIG, the cohort described by [Desmedt et al.](https://pubmed.ncbi.nlm.nih.gov/17545524/). We predict recorded ER status. The cohort is independent of the earlier Hatzis comparison. The analyses here train new selectors and models, with no transfer of a patient model. All five hospital holdouts reuse participants from the cross-validation analysis.

## Check the reported numbers without downloading data

Keep this directory next to software and exchange_distance in the unpacked supplement. From this directory run

    python -B check.py results
    python -B geometry.py results

The first script checks eligibility and the four choices using exact fractions, rebuilds replacement counts, Jaccard summaries and paired contrasts, and checks means against the hospital file. The second checks the ordering and the exceptional singleton case in Method S1.26. These checks use anonymised panel membership codes, five training scores per bank, distances, decisions and arrays of aggregate AUROCs. They cannot reconstruct patient predictions. The first entry in each array is the observed mean and the remaining 2,000 entries are paired draws.

## Refit from public data

From the archive root, install the public refit dependencies in a fresh environment with python -m pip install -r requirements-transbig.txt. Work in a private output directory. The reported Linux environment used CPython 3.12.3, NumPy 2.5.1, pandas 3.0.3, SciPy 1.18.1, scikit-learn 1.9.0 and joblib 1.6.0. The scripts use the supplied WrapEvoFS research snapshot. Change the worker count to suit available resources. From this directory run

    umask 077
    D="$(mktemp -d)"
    python -B prepare_gse7390.py --out "$D/cohort"
    python -B train.py --data "$D/cohort/input.npz" --private "$D/work" --workers 8
    python -B evaluate.py --data "$D/cohort/input.npz" --private "$D/work" --out "$D/summary" --workers 8
    python -B check.py "$D/summary"
    python -B geometry.py "$D/summary"

Only the preparation command downloads files, the [GSE7390 matrix](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE7390) and the associated data dictionary from NCBI. It also accepts both files already present in its output folder. The script checks the supplied file hashes and fails if upstream files change. Keep all row-level data and generated training files in the private working directory. No source matrices, labels assigned to individuals, participant IDs, models or patient predictions are supplied here. Compare the new cohort_audit.json with results/cohort_audit.json, and compare the CSVs in summary with results. Local times and byte-level container hashes can differ. Platform and library differences can also affect fitted forests and near-ties.

## Analysis plan and units

plan.json was recorded before fitting. centres.txt specifies the secondary hospital design added after confirming hospital availability, also before fitting. design_record.txt gives the contemporaneous timestamps and file hashes. These timestamps document the internal design record. Training seals all 15 decisions files. Evaluation checks the input and decision hashes before and after scoring. The automatic policy at size eight would enter the redundancy branch in every split. For the stated operator comparison we instead force single and double proposals for all splits. Each operator uses the same grouped start and protected features. The primary contrast is single-exchange run voting minus the most frequent eligible panel in mean replacements in repeated cross-validation. The comparison does not evaluate the complete adaptive policy.

- cv uses two stratified five-fold repeats. site holds out GUY, IGR, JRH, KAR and RH in that order. Averages give hospitals equal weight.
- Each training split contributes 20 five-seed banks per operator and 190 unordered pairs. Counts describe overlapping pairs. Within each operator, all four rules see identical returned candidates. Both operators have the same proposal budget and can differ in coverage.
- summary.csv reports run voting minus the named rule for AUROC. pairs.csv uses the same direction for replacements and gives counts by sign at pair and training-split level. double_minus_single.csv subtracts single exchanges from double exchanges. Limits in both discrimination tables are conditional percentile intervals on the AUROC difference.
- The vote and frequency tie columns in choices.csv count distinct candidates tied at each maximum. In bank_audit.json, code is the first run index for each panel, distance is indexed by run, and the integer feature codes in arms and fixed are consistent across splits. The run identifiers within a bank do not represent individuals.
- Seed J compares banks on fixed training inputs. Fold J compares training sets using the same schedule. The fixed controls start, rfe and screen have no seed variability. Schedules, pairs, folds and the two designs are dependent.


## Table S46 and a development-only final fit

From the parent directory run

    python -B cohort/procedure.py
    python -B cohort/freeze.py --procedure start --out ../example_start
    python -B cohort/freeze.py --procedure rfe --out ../example_rfe
    python -B cohort/freeze.py --procedure run --out ../example_vote

The first command reads only membership codes and summary estimates. It recomputes Jaccard agreement for each repeat using the ten training-fold pairs and the same proposal schedule in both members of a pair. The two illustrative selection rules compare only procedures that pass the specified performance requirement. The thresholds were chosen to illustrate how decisions depend on the rule. The clinical study did not use these thresholds. Hospital holdouts use the same participants and do not enter the cross-validation decision.

The other commands use synthetic data by default. They illustrate alternative choices. In a new project decide on one procedure in advance. To fit it to private development data, supply --development development.npz with only X (finite numeric samples by probes), names (unique Unicode probe identifiers in column order) and y (binary labels 0/1). Exclude identifiers and all evaluation samples. Never replace the full profile with just the eight selected probes. For each sample take midranks across the complete ordered input, divided by its probe count. Retain nonconstant probes and screen the top 60 by training ANOVA. The initial and voting procedures start from eight grouped representatives. Single exchanges protect the top four and use a fixed bank of five seeds, overriding the automatic policy. RF-RFE uses eight probes and step five.

The output contains protocol.json, forest.joblib and checksums.json. Keep it private. For independent evaluation verify the files, match the full ordered inputs, repeat the stated rank transformation, then extract panel_order. Do not screen, regroup or refit on test data. Load only trusted estimators in the recorded environment. The scripts do not choose a seed set using validation results.

## One fixed seed set

Run python -B seed_sensitivity.py here to check the released scores in results/single_seed_auroc.csv. For a fresh evaluation run python -B seed_sensitivity.py "$D/summary" after evaluate.py. That step pools the five held-out folds within each repeat for each planned five-seed set, then averages its two AUROCs. Each score is from the single-exchange run vote. The calculation uses no hospital holdouts. Order follows plan.json. A set passes when the mean exceeds the minimum by more than 0.001 and fails when below it by more than 0.001. Both boundaries belong to hold. The thresholds are retrospective illustrations. Fix the seeds before assessment and retain all results.

## Matching the target to the refit

The procedure.py example reconstructs the mean target in Table S46. For both targets use ../priority/README.md from the archive root. A fixed-set failure cannot be resolved by choosing a better set. Only a passing procedure can be fitted with --decision. The earlier --procedure examples only illustrate individual fits. The two archived evaluations are linked by ../priority/check.py. The original script produced all common outcomes. The subsequent script exports the twenty rows of repeat scores from the same sealed decisions.

## New development data

Use choose_new.py with development summaries from the two five-fold repeats. See the input table and two commands in the root README. It calls procedure.choose and returns a comparison. The TRANSBIG plan and freeze.py --decision are specific to the original development matrix. Keep independent evaluation data separate.
