"""Audited binary AUROC correction for the unchanged stage 4 lock.

The original audit stopped before publishing scores. Binary AUROC must rank
class 1 alone. Finite precision can give different ties in the two columns
of an RF probability matrix. Preserve the original protocol and every mask.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import assess_adaptive as original
import numpy as np
from sklearn.metrics import roc_auc_score
from train_adaptive import HERE, check, read, save, sha


def positive_auc(y, score, weights):
    """Weighted U statistic on the positive-class score with exact tie groups."""
    _, groups = np.unique(score, return_inverse=True)
    order = np.argsort(groups, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(groups[order])) + 1]
    pos = np.add.reduceat(weights[:, order] * (y[order] == 1), starts, axis=1)
    neg = np.add.reduceat(weights[:, order] * (y[order] == 0), starts, axis=1)
    twice_wins = (pos * (2 * neg.cumsum(axis=1) - neg)).sum(axis=1)
    return twice_wins / (2 * pos.sum(axis=1) * neg.sum(axis=1))


def synthetic_checks():
    # Tied positive scores with a one-ULP difference in the other column.
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([.2, .2, .4, .6, .8, .8])
    q = 1 - p
    q[0] = np.nextafter(q[0], 1.)
    weights = original.weights_for(y)
    value = positive_auc(y, p, weights)
    check(value[0] != positive_auc(1 - y, q, weights)[0], "Tie example not discriminating")
    for i in [0, 1, 51, -1]:
        rows = np.repeat(np.arange(len(y)), weights[i])
        check(abs(value[i] - roc_auc_score(y[rows], p[rows])) < 1e-12, "Binary tied example")
    y = np.repeat(np.arange(7), 5)
    check(np.allclose(original.bootstrap_auc(y, np.full((len(y), 7), 1/7),
                                             original.weights_for(y)), .5), "Multiclass ties")


def run(out):
    synthetic_checks()
    print("Binary and multiclass tie checks passed.", flush=True)
    multiclass = original.bootstrap_auc
    binary_audits = []

    def corrected(y, probabilities, weights):
        if probabilities.shape[1] != 2:
            return multiclass(y, probabilities, weights)
        values = positive_auc(y, probabilities[:, 1], weights)
        inverse = positive_auc(1 - y, probabilities[:, 0], weights)
        indices = [0, 1, -1]
        for i in indices:
            target = roc_auc_score(y, probabilities[:, 1], sample_weight=weights[i])
            check(abs(values[i] - target) < 1e-12, "Positive-class AUROC mismatch")
        binary_audits.append(float(np.max(np.abs((inverse[indices] - values[indices]) / 2))))
        return values

    # Restrict the substitution to AUROC computation. Both original lock audits
    # run untouched, including the hashes of the original scoring and training files.
    digest = sha(Path(__file__))
    with patch.object(original, "bootstrap_auc", corrected):
        original.assess(out)
    check(digest == sha(Path(__file__)), "Corrected scorer changed during assessment")
    report = read(out / "validation.json")
    report.update(binary_scorer="positive class only", corrected_entry_sha256=digest,
                  binary_two_column_audit_failures=sum(d >= 1e-12 for d in binary_audits),
                  max_binary_two_column_audit_difference=max(binary_audits))
    save(out / "validation.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "run")
    run(parser.parse_args().out)
