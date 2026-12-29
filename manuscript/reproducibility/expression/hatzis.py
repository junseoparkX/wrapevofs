"""Training and independent validation cohorts for the IHC-only ER label on GPL96."""
from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

if __package__:
    from .stjude import check, sha
else:
    from stjude import check, sha

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
TRAIN = "GSE25055"
TEST = "GSE25065"
PAPER = "https://pubmed.ncbi.nlm.nih.gov/21558518/"
URLS = {acc: f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE25nnn/{acc}/matrix/{acc}_series_matrix.txt.gz"
        for acc in (TRAIN, TEST)}
URLS["GPL96"] = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL96/annot/GPL96.annot.gz"
DIGESTS = {
    TRAIN: "9f8a94a9226f38d16380d776ab007c0453c3d31c9915d69562d5854baf3d6777",
    TEST: "adac6710a8452be19e0f73070668b186a282ebeb34f9aaec09c884906034f6e9",
    "GPL96": "88e0b22362bac779eb220b3b185c80faa6510a92b9358eaad159a561ab4351c4",
}
N = {TRAIN: 310, TEST: 198}
P = 22283
PROBE_HASH = "4eaf5f529c6429e2045abce840cb303e72b48dbd867dc742ddae63fcc88201fb"
LABELS = {"N": 0, "P": 1}
ESR1 = ("205225_at", "211233_x_at", "211234_x_at", "211235_s_at", "211627_x_at",
        "215551_at", "215552_s_at", "217163_at", "217190_x_at")


def checked_path(key):
    path = RAW / URLS[key].split("/")[-1]
    check(sha(path) == DIGESTS[key], f"Unexpected archive digest for {key}")
    return path


def _check_probes(probes):
    check(len(set(probes)) == len(probes) == P, "Probe count or uniqueness")
    fingerprint = hashlib.sha256("\n".join(sorted(probes)).encode()).hexdigest()
    check(fingerprint == PROBE_HASH, "Probe identifiers do not match discovery GPL96")


def verify_annotation():
    """Return platform symbols after checking both GEO fields for direct ESR1 probes."""
    with gzip.open(checked_path("GPL96"), "rt", encoding="latin1") as stream:
        for line in stream:
            if line.startswith("!platform_table_begin"):
                break
        header = next(stream).rstrip("\r\n").split("\t")
        symbol, entrez = header.index("Gene symbol"), header.index("Gene ID")
        probes, direct, symbols = [], [], {}
        for line in stream:
            if line.startswith("!platform_table_end"):
                break
            fields = line.rstrip("\r\n").split("\t")
            probes.append(fields[0])
            symbols[fields[0]] = fields[symbol]
            if "ESR1" in fields[symbol].split(" /// ") or "2099" in fields[entrez].split(" /// "):
                check(fields[symbol] == "ESR1" and fields[entrez] == "2099", "Ambiguous ESR1 label")
                direct.append(fields[0])
    _check_probes(probes)
    check(set(direct) == set(ESR1), "Unexpected ESR1 probe list")
    return symbols


def _read(accession, exclude_esr1):
    if exclude_esr1:
        verify_annotation()
    # Exact key match. The separate hybrid IHC/ESR1 and expression fields are never labels.
    prefix = "er_status_ihc:"
    ids = platform = status = None
    with gzip.open(checked_path(accession), "rt", encoding="latin1") as stream:
        for line in stream:
            if line.startswith("!series_matrix_table_begin"):
                break
            if not line.startswith("!Sample_"):
                continue
            key, *values = [v.strip('"') for v in line.rstrip("\r\n").split("\t")]
            if key == "!Sample_geo_accession":
                ids = values
            elif key == "!Sample_platform_id":
                platform = values
            elif key == "!Sample_characteristics_ch1" and any(v.startswith(prefix) for v in values):
                check(status is None and all(v.startswith(prefix) for v in values), "IHC field")
                status = [v[len(prefix):].strip() for v in values]
        check(ids is not None and len(set(ids)) == len(ids) == N[accession], "Sample IDs")
        check(platform == ["GPL96"] * len(ids), "Platform mismatch")
        check(status is not None and len(status) == len(ids), "Missing IHC ER status")
        frame = pd.read_csv(stream, sep="\t", index_col=0, nrows=P)
    check(frame.columns.tolist() == ids, "Sample order")
    _check_probes(frame.index.tolist())
    outcome = pd.Series(status, index=ids, name="er_status_ihc").map(LABELS).dropna().astype(int)
    check(outcome.nunique() == 2, "Need both IHC classes")
    if accession == TRAIN:
        check(outcome.value_counts().to_dict() == {0: 131, 1: 174}, "Discovery label counts")
    if exclude_esr1:
        frame = frame.drop(index=list(ESR1))
    # Canonical alignment and row-local ranks. Exclude direct probes before ranking.
    x = frame.loc[:, outcome.index].sort_index().T
    values = x.to_numpy(dtype=float, copy=True)
    check(np.isfinite(values).all(), "Nonfinite expression")
    for start in range(0, len(values), 32):
        block = values[start:start + 32]
        block[:] = rankdata(block, axis=1, method="average") / values.shape[1]
    return pd.DataFrame(values, index=x.index, columns=x.columns), outcome


def load_training(*, exclude_esr1=False):
    """Discovery cohort only. Apply feature screening separately within each training subset."""
    return _read(TRAIN, exclude_esr1)


def load_test(*, exclude_esr1=False):
    """Read the separate validation cohort only after all development decisions are locked."""
    return _read(TEST, exclude_esr1)
