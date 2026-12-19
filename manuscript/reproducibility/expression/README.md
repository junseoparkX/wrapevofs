# Expression benchmarks

Use the published partitions supplied by the original repositories. Obtain these four source archives under their own terms and place the compressed files unchanged in a new raw/ folder here. The loaders check the compressed SHA-256 values recorded in stjude.py and hatzis.py. A new provider revision will fail that check. The software does not download or transmit data.

- [Stjude_Leukemia.zip](https://leo.ugr.es/elvira/DBCRepository/Leukemia/Stjude_Leukemia.zip) from [ELVIRA](https://leo.ugr.es/elvira/DBCRepository/Leukemia/Stjude.html).
- [GSE25055_series_matrix.txt.gz](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE25nnn/GSE25055/matrix/GSE25055_series_matrix.txt.gz) and [GSE25065_series_matrix.txt.gz](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE25nnn/GSE25065/matrix/GSE25065_series_matrix.txt.gz).
- [GPL96.annot.gz](https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL96/annot/GPL96.annot.gz) for the ESR1 sensitivity analysis.

Run the commands in this directory with the dependencies in the parent folder. Use an empty output folder. Do not redistribute the inputs or newly produced training records.

    python -B train_adaptive.py --workers 3 --out run
    python -B score_locked.py --out run
    python -B compare.py --out run

The first stage reads training expressions and checksums compressed inputs, including unopened test files. It fits each of three tasks on the full training set and five stratified four-fifths refits. Both Hatzis tasks use the same people. Full profiles are required for the within-sample ranks. Constant filtering and top-60 ANOVA occur separately in each training partition. The matched-size RFE comparison was added after the original analysis. Its fit is now included in the training stage with the other five methods. The evaluation command verifies the seals before reading test profiles, uses the positive-class score for binary outcomes and macro one-versus-rest for St. Jude, then checks the 2,000 stratified draws. Intervals condition on fitted models.

The final command compares the selected six methods and their recorded contrasts against aggregate rows in reference/. Additional historical methods in the reference files are outside this replay. For example, the original St. Jude fit selected eight probes with test AUROC 0.9619. RFECV selected 55 with 0.9912. See Table 2. An alternative platform or release may change borderline decisions. Preserve any drift for investigation.
