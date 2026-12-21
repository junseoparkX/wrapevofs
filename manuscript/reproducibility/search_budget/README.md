# Search budget and genetic operators in TCGA

Figure 5 summarises a retrospective comparison in 491 participants. Use Python 3.10 or later to run check_budget.py. It compares aggregate estimates with the six screen-by-repeat summaries, checks the matched evaluation counts and confirms the number of choices shared with exhaustive search. It does not re-fit the models or recompute intervals from participant predictions.

The four schedules use population size followed by generation count. Each schedule has five run seeds per training condition. The full GA and uniform draw use the same first population and the same number of unique evaluations in each run. The no_cross and no_mut variants retain fallback to uniform sampling after 12 failed attempts. Conditional draws matched0, matched1 and matched2 also preserve the pattern of repeated evaluations across the five runs. Each condition has its own set of 166 to 368 possible single exchanges. The common start remains eligible. The last schedule covers all legal exchanges, with no repeated candidates within a run.

- search_budget_table.csv reports the overall estimates at all 28 settings.
- summary.csv and repeats.csv give the estimates at each level of aggregation. The equal_mean rows weight three screens and two repeats equally.
- contrasts.csv subtracts the reference from the method. Intervals are paired class-stratified participant bootstrap percentiles conditional on the fitted models. The matched_mean reference averages three conditional draws within each bootstrap sample.
- diagnostics.csv records 30 dependent conditions per setting. A blank fallback field denotes a control with no failed genetic proposals.
- exploratory_recovery.csv records agreement with the exhaustive local choice. This was a post hoc analysis. The exhaustive choice maximises no held-out score.
- plan.json records the search design. operators.py implements proposal generation, ablations and matched draws. It imports the package under software/src. The simulate function accepts an objective callback and validates GA and uniform paths against the packaged routine.

These files contain no individual-level observations, gene lists or fitted objects.

For the 4 by 3 schedule, 30 conditions × five runs × 12 proposals give 1,800 slots. For the GA and each matched draw, removing 95 cross-run revisits leaves 1,705 distinct exchanges. Adding four starts per condition (sizes 5 through 8) gives 1,825 evaluations. The average of the 30 exchange coverage fractions is 18.75% and excludes starting panels. Uniform search matches each run's budget but visits 1,670 distinct exchanges. Run python -B check_protocol.py from the parent directory to check these counts.
