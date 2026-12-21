import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
import pandas as pd
WIDTH_MM = 170
W, H = WIDTH_MM, 174
PRIMARY = "regret_constrained_medoid"
BRANCHES = {"svm_l1": "SVM-L1", "xgboost": "XGBoost", "boruta_rf": "Boruta-RF"}
CENTRES = [20, 32, 44]
T, O, GREY, GRID = "#15857F", "#D58B44", "#4E616A", "#DAE3E8"
# Position in mm from the top, with a gap for each comparison family.
ROWS = [
    (83, "rfecv_only", "RFECV-only"),
    (88, "elastic_net_native", "Elastic Net"),
    (93, "stability_native", "Stability selection"),
    (104, "highest_locking_score", "Highest score"),
    (109, "legacy_top3_medoid", "Top-three medoid"),
    (114, "unrestricted_medoid", "Full-bank medoid"),
    (125, "elastic_net_matched", "Elastic Net"),
    (130, "stability_matched", "Stability selection"),
    *((130 + i * 5, f"random_bank_rep_{i:02}", f"Random bank {i}") for i in range(1, 6)),
]

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5, "xtick.labelsize": 7.1, "ytick.labelsize": 7.1, "axes.labelsize": 7.5,
    "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
    "axes.linewidth": .55, "axes.edgecolor": GREY, "xtick.major.width": .55,
    "xtick.major.size": 2.4, "text.color": "black", "axes.labelcolor": "black",
    "xtick.color": "black", "ytick.color": "black", "legend.frameon": False,
    "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "tcga-estimation",
    "figure.facecolor": "white", "savefig.facecolor": "white", "lines.solid_capstyle": "round",
})


def load(data):
    df = pd.read_csv(data / "figure_values.csv").set_index(["branch", "method"])
    draws = pd.read_csv(data / "paired_bootstrap.csv").set_index("resample")
    assert df.index.is_unique and draws.index.is_unique
    assert len(draws) == 2000 and set(draws.columns) == set(BRANCHES)
    names = {PRIMARY, "direct", *(m for _, m, _ in ROWS)}
    assert set(df.index) == {(b, m) for b in BRANCHES for m in names}
    for branch in BRANCHES:
        block = df.loc[branch]
        direct = block.loc["direct"]
        assert block.mean_features.gt(0).all() and block.auroc.between(0, 1).all()
        comparisons = block.drop(index=PRIMARY)
        np.testing.assert_allclose(comparisons.delta_auroc, block.loc[PRIMARY, "auroc"] - comparisons.auroc,
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.percentile(draws[branch], [2.5, 97.5]),
                                   [direct.delta_ci_low, direct.delta_ci_high], rtol=0, atol=1e-12)
        assert draws[branch].between(-.048, .025).all()
        assert (comparisons.delta_ci_low <= comparisons.delta_ci_high).all()
        assert comparisons.delta_ci_low.min() >= -.033 and comparisons.delta_ci_high.max() <= .073
        for k in (PRIMARY, "direct"):
            assert .799 <= block.loc[k].auroc_ci_low <= block.loc[k].auroc_ci_high <= .861
        for y, method, _ in ROWS:
            if y >= 125:
                assert block.loc[method, "mean_features"] == block.loc[PRIMARY, "mean_features"]
    return df, draws


def delta(value, precision=4):
    return f"{value:+.{precision}f}".replace("-", "−")


def text(fig, x, y, label, size=7.5, align="left", weight="normal"):
    return fig.text(x / W, 1 - y / H, label, ha=align, va="center", fontsize=size, fontweight=weight)


def line(fig, x1, x2, y):
    fig.add_artist(Line2D([x1/W, x2/W], [1-y/H]*2, transform=fig.transFigure,
                          zorder=4, linewidth=.5, color=GRID))


def heading(fig, name, x, top, width, height, label):
    frame = fig.add_axes([x/W, 1-(top+height)/H, width/W, height/H], label=name)
    frame.set_axis_off()
    frame.text(0, 1, name, transform=frame.transAxes, fontsize=11, fontweight="bold", va="center")
    text(fig, x+5, top, label, 9)
    return frame


