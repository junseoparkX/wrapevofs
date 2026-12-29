"""Probe-level summaries, comparison with the archive and offline consistency checks."""
from train_adaptive import DATASETS, HERE, check, hatzis
import numpy as np
import pandas as pd

REFERENCE = HERE / "reference" / "conditional"
DRAWS = (0, 1, 2)
ARMS = ("adaptive", "grouped_seed")
HATZIS = ("hatzis", "hatzis_no_esr1")
PROBES = ["Analysis", "Affymetrix probe ID", "GPL96 gene symbol", "Full initial (1=yes)",
          "Full adaptive (1=yes)", "Initial refits (of 5)", "Adaptive refits (of 5)"]
CONTROLS = ["Analysis", "Draw (zero based)", "Shared probes", "Jaccard", "Adaptive only",
            "Conditional control only", "AUROC adaptive minus control", "Lower 95%", "Upper 95%",
            "Identical refits (of 5)"]
TABLES = {"summary.csv": ["dataset", "replicate"],
          "paired.csv": ["dataset", "method", "replicate"],
          "budgets.csv": ["dataset", "part", "replicate"],
          "agreement.csv": ["dataset", "part", "replicate", "reference"],
          "Hatzis_probes.csv": PROBES[:2], "Hatzis_controls.csv": CONTROLS[:2]}


def probe_tables(panels, paired, symbols):
    """Count probe IDs, keeping different probes with the same symbol separate."""
    contrasts = paired.set_index(TABLES["paired.csv"], verify_integrity=True)
    probes, controls = [], []
    for d in HATZIS:
        full = panels[d, 0]
        all_ids = {p for i in range(6) for m in ARMS for p in panels[d, i][m]}
        if d == "hatzis_no_esr1":
            check(not set(hatzis.ESR1).intersection(p for i in range(6) for names in panels[d, i].values()
                                                 for p in names), "ESR1 probe survived exclusion")
        for probe in sorted(all_ids):
            flags = [int(probe in full[m]) for m in ("grouped_seed", "adaptive")]
            counts = [sum(probe in panels[d, i][m] for i in range(1, 6)) for m in ("grouped_seed", "adaptive")]
            probes.append([d, probe, symbols[probe], *flags, *counts])

        def label(ids):
            return " | ".join(f"{p} {symbols[p]}".strip() for p in sorted(ids))

        a = set(full["adaptive"])
        for r in DRAWS:
            b = set(full[r])
            row = contrasts.loc[d, "adaptive", r]
            same = sum(set(panels[d, i]["adaptive"]) == set(panels[d, i][r]) for i in range(1, 6))
            check(same == row.identical_refits, "Conditional refit count")
            controls.append([d, r, len(a & b), len(a & b) / len(a | b), label(a - b), label(b - a),
                             row.delta_auc, row.lower, row.upper, same])
    return pd.DataFrame(probes, columns=PROBES), pd.DataFrame(controls, columns=CONTROLS)


def load(name, directory=REFERENCE):
    return pd.read_csv(directory / name, float_precision="round_trip", keep_default_na=False)


def indexed(name, directory=REFERENCE):
    return load(name, directory).set_index(TABLES[name], verify_integrity=True).sort_index()


def compare(out):
    for name in TABLES:
        fresh = indexed(name, out)
        ref = indexed(name)
        pd.testing.assert_frame_equal(fresh, ref, check_dtype=False, check_exact=False, rtol=0, atol=1e-12)
        print("Verified", len(fresh), name, "rows")


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def check_hatzis(original, paired, agreement):
    probes = indexed("Hatzis_probes.csv")
    controls = indexed("Hatzis_controls.csv")
    check(len(probes) == 34 and len(controls) == 6, "Hatzis table inventory")
    for d in HATZIS:
        rows = probes.loc[d]
        symbols = rows[PROBES[2]].to_dict()
        if d == "hatzis_no_esr1":
            check(set(rows.index).isdisjoint(hatzis.ESR1) and "ESR1" not in symbols.values(), "ESR1 exclusion")
        full = {}
        for i, arm in enumerate(("grouped_seed", "adaptive")):
            flags, counts = rows[PROBES[3 + i]], rows[PROBES[5 + i]]
            check(flags.isin([0, 1]).all() and counts.isin(range(6)).all(), "Probe flags or frequencies")
            full[arm] = set(rows.index[flags == 1])
            rec = original.loc[d, arm]
            check(len(full[arm]) == rec["size"], "Full panel size")
            close(counts.sum() / 5, rec.mean_refit_size)
            rate = counts.sum() / (5 * rec.p)
            variance = (counts * (5 - counts)).sum() / (20 * rec.p)
            close(1 - variance / (rate * (1 - rate)), rec.nogueira)
        if d == "hatzis":
            check(full["grouped_seed"] - full["adaptive"] == {"209602_s_at"} and
                  full["adaptive"] - full["grouped_seed"] == {"217838_s_at"}, "Full-panel exchange")
            for p, gene, count in [("209602_s_at", "GATA3", 5), ("217838_s_at", "EVL", 0)]:
                check(symbols[p] == gene and all(rows.loc[p, name] == count for name in PROBES[5:]),
                      "Exchange annotation or refit frequency")

        def decode_labels(text):
            labels = text.split(" | ") if text else []
            ids = {label.split()[0] for label in labels}
            check(labels == [f"{p} {symbols[p]}".strip() for p in sorted(ids)], "Probe label mismatch")
            return ids

        for r in DRAWS:
            row = controls.loc[d, r]
            minus, plus = (decode_labels(row[col]) for col in CONTROLS[4:6])
            a = full["adaptive"]
            check(minus <= a and not plus & a and len(minus) == len(plus), "Probe differences")
            control = (a - minus) | plus
            check(len(a & control) == row["Shared probes"], "Shared probes")
            for m, names in full.items():
                close(len(names & control) / len(names | control), agreement.loc[d, 0, r, m].jaccard)
            close(row["Jaccard"], agreement.loc[d, 0, r, "adaptive"].jaccard)
            match = paired.loc[d, "adaptive", r]
            close([row[c] for c in CONTROLS[6:]],
                  [match.delta_auc, match.lower, match.upper, match.identical_refits])


def check_reference():
    """Cross-check published aggregates without reading training or test files."""
    original = load("summary.csv", REFERENCE.parent).set_index(["dataset", "method"], verify_integrity=True)
    comparisons = load("paired.csv", REFERENCE.parent).set_index(
        ["dataset", "method", "reference"], verify_integrity=True)
    summary = indexed("summary.csv")
    paired = indexed("paired.csv")
    budgets = indexed("budgets.csv")
    agreement = indexed("agreement.csv")
    check([len(summary), len(paired), len(budgets), len(agreement)] == [9, 18, 54, 108], "Table inventory")
    check(summary.method.eq("matched_uniform").all() and paired.reference.eq("matched_uniform").all(),
          "Wrong conditional comparison")
    common = ["proposals", "unique", "shared_initial", "discovery_fits", "lock_fits", "size", "mode"]
    check(budgets.groupby(level=["dataset", "part"])[common].nunique().eq(1).all().all(),
          "Different budgets across draws")
    for r in DRAWS:
        b = budgets.xs(r, level="replicate")
        check([b[c].sum() for c in ("proposals", "unique", "discovery_fits", "lock_fits")] ==
              [840, 746, 2238, 270], "Conditional budget totals")
        for d in DATASETS:
            row = summary.loc[d, r]
            for m in ARMS:
                ref = original.loc[d, m]
                pair = paired.loc[d, m, r]
                close([ref.test_auc - row.test_auc, ref["size"] - row["size"],
                       ref.refit_jaccard - row.refit_jaccard, ref.group_jaccard - row.group_jaccard],
                      [pair.delta_auc, pair.delta_size, pair.delta_jaccard, pair.delta_group])
                check(pair.lower <= pair.upper and row.lower <= row.upper, "Reversed interval")
                matches = []
                for i in range(6):
                    match = agreement.loc[d, i, r, m]
                    matches.append(match.same_panel)
                    check(0 <= match.jaccard <= 1 and match.same_panel == (match.jaccard == 1),
                          "Panel identity or overlap")
                    if m == "adaptive":
                        rec = b.loc[d, i]
                        check(rec.shared_initial <= rec.shared_with_adaptive and
                              rec.shared_with_adaptive + rec.new_evaluations == rec["unique"] and
                              rec.discovery_fits == 3 * rec["unique"] and rec.lock_fits == 15 and
                              rec.proposals == (0 if rec["mode"] == "retain" else 60), "Budget arithmetic")
                        check(rec.same_primary == match.same_panel, "Budget identity mismatch")
                        close(rec.jaccard_primary, match.jaccard)
                check(matches[0] == pair.same_panel and sum(matches[1:]) == pair.identical_refits,
                      "Full panel or refit identity")
            close([b.loc[d, 0]["size"], b.loc[d].iloc[1:]["size"].mean()], [row["size"], row.mean_refit_size])
    check_hatzis(original, paired, agreement)
    simple = comparisons.loc["hatzis", "adaptive", "random"]
    close(simple.delta_auc, original.loc["hatzis", "adaptive"].test_auc - original.loc["hatzis", "random"].test_auc)
    print("Checked 54 budgets, 108 panel comparisons, 9 conditional summaries, 18 paired contrasts,")
    print("34 probe frequencies and 6 Hatzis control records using aggregate tables only.")
    print(f"Hatzis adaptive minus size-matched random: {simple.delta_auc:+.5f}")
    for r in DRAWS:
        rec = paired.loc["hatzis", "adaptive", r]
        print(f"Hatzis adaptive minus conditional draw {r}: {rec.delta_auc:+.5f} "
              f"[{rec.lower:+.5f}, {rec.upper:+.5f}], {rec.identical_refits}/5 identical refits")
