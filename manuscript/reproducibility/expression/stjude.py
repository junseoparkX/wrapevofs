"""St Jude ALL subtype task. Only read the specified split of the ELVIRA archive."""
from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.feature_selection import f_classif

HERE = Path(__file__).resolve().parent
URL = "https://leo.ugr.es/elvira/DBCRepository/Leukemia/Stjude_Leukemia.zip"
SOURCE = "https://leo.ugr.es/elvira/DBCRepository/Leukemia/Stjude.html"
PAPER = "https://pubmed.ncbi.nlm.nih.gov/12086872/"
ARCHIVE = HERE / "raw" / URL.split("/")[-1]
SHA256 = "6001d7441b9aa6edaa434032832b226cd1bd6d671a870427ef9b10cb78c41b5d"
P = 12558
# Training-file names and the original class order in ALL/ALL.names.
LABELS = ("BCR-ABL", "E2A-PBX1", "Hyperdip>50", "MLL", "T-ALL", "TEL-AML1", "OTHERS")
STEMS = tuple(s.replace(">", "") for s in LABELS)
SIZES = {"train": (9, 18, 42, 14, 28, 52, 52), "test": (6, 9, 22, 6, 15, 27, 27)}


def check(ok, description):
    if not ok:
        raise ValueError(description)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(split):
    check(sha(ARCHIVE) == SHA256, "Unexpected St Jude archive digest")
    blocks, y = [], []
    with ZipFile(ARCHIVE) as z:
        text = z.read("ALL/ALL.names").decode("ascii")
        header, *columns = [s.strip() for s in text.splitlines() if s.strip()]
        check(header == ",".join(LABELS) + ".", "Unexpected ALL subtype order")
        check(all(s.partition(":")[2].strip() == "continuous." for s in columns), "Probe types")
        names = [s.partition(":")[0].strip() for s in columns]
        check(len(set(names)) == len(names) == P and all(names), "Probe count or duplicates")
        for label, stem in enumerate(STEMS):
            member = f"ALL/{stem}-{split}.data"
            rows = [line.strip().split(b",") for line in z.read(member).splitlines() if line.strip()]
            check(len(rows) == SIZES[split][label], "Unexpected published subtype size")
            check(all(len(row) == P + 1 and row[-1].decode("ascii") == LABELS[label]
                      for row in rows), "Probe alignment or subtype mismatch")
            blocks.append(np.array([row[:-1] for row in rows], dtype=float))
            y.extend([label] * len(rows))
    values = np.vstack(blocks)
    check(np.isfinite(values).all(), "Nonfinite expression")
    x = pd.DataFrame(rankdata(values, axis=1, method="average") / P, columns=names)
    x.index = pd.Index([f"{split}_{i}" for i in range(len(x))])
    return x, pd.Series(y, index=x.index, name="ALL_subtype")


def load_training():
    """Return all 215 training observations, before any supervised screening."""
    return _read("train")


def load_test():
    """Call only after model choices are locked. No fitting or screening here."""
    return _read("test")


def screen(x, y, k=60):
    """ANOVA top k computed separately inside each training subset, in input order."""
    check(x.index.equals(y.index), "Training row order")
    varying = x.loc[:, x.nunique() > 1]
    check(0 < k <= varying.shape[1], "Insufficient varying features")
    scores = f_classif(varying, y)[0]
    order = np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")
    return varying.iloc[:, np.sort(order[:k])]
