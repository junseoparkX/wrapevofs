"""Rebuild Figure S35 from the supplied aggregate estimates."""
from pathlib import Path
from itertools import product
import json

import panels as p
from matplotlib import pyplot as plt, rcParams
import matplotlib as mpl
from matplotlib.patches import Patch
from matplotlib.text import Text
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "plates"
QA = OUT / "qa"
QA.mkdir(parents=True, exist_ok=True)
WIDTH_MM = 170
RULES = ("run", "mode", "unique", "best", "start", "rfe", "screen")
NAMES = ("Run voting", "Most frequent", "Distinct panels", "Highest score",
         "Initial panel", "RF-RFE (8)", "Screen (60)")
OPS = ("single", "double")
TEAL, ORANGE = "#087E78", "#D47D30"
BLUE, PURPLE = "#416EA1", "#89618D"
LINK, GRID = "#93A9B1", "#D9E2E6"
ARM = ((BLUE, "o"), ("#AC512E", "^"))
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
                 "font.size": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                 "svg.fonttype": "none", "svg.hashsalt": "wrap-repeatability",
                 "axes.unicode_minus": True, "xtick.major.size": 2.4,
                 "ytick.major.size": 0})

def verify_layout(sheet, axes, tag, labels=False):
    """Check aligned frames and plotting regions before every export."""
    names = [ax.get_label() for ax in axes]
    rows = [names[i:i+2] for i in range(0, len(names), 2)]
    columns = [names[::2], names[1::2]]
    boxes = {a.get_label(): a.get_position() for a in axes}
    for group in rows:
        np.testing.assert_allclose(boxes[group[0]].bounds[1:],
                                   boxes[group[1]].bounds[1:], atol=1e-7)
    for group in columns:
        for key in group[1:]:
            for field in ("x0", "width", "height"):
                np.testing.assert_allclose(getattr(boxes[group[0]], field),
                                           getattr(boxes[key], field), atol=1e-7)
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ImportError:
        return
    require_matplotlib_panel_alignment(
        sheet.fig, axes=axes, panel_ids=names, row_groups=rows, column_groups=columns,
        require_panel_labels=labels, strict=True, json_out=QA / (tag + ".json"))

def export(sheet, axes, name):
    fig = sheet.fig
    fig.canvas.draw()
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text():
            assert t.get_fontsize() >= 7., (t.get_text(), t.get_fontsize())
    verify_layout(sheet, sheet.frames, name + "_alignment", True)
    verify_layout(sheet, axes, name + "_axes")
    assert abs(fig.get_figwidth() * 25.4 - WIDTH_MM) < 1e-5
    title = "WrapEvoFS Figure " + name.removeprefix("fig")
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "Title": title})
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None, "Title": title})
    fig.savefig(OUT / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(OUT / f"{name}.png", dpi=360)
    plt.close(fig)

def table(file, keys):
    df = pd.read_csv(DATA/file, float_precision="round_trip").set_index(keys)
    assert df.index.is_unique
    return df

def layout(title, height, step, plot_height, x0=25, y0=15, width=54):
    sheet = p.Sheet(height)
    axes = []
    for i, text in enumerate(title):
        row, col = divmod(i, 2)
        x, y = col * 85, row * step
        letter = "abcdef"[i]
        sheet.panel(letter, text, x+3, y+4, 79, step-4)
        axes.append(sheet.ax(x0+x, y0+y, width, plot_height, f"plot_{letter}"))
    return sheet, axes

def frame(ax, lim, ticks, labels, title):
    ax.set(xlim=lim, ylim=(len(labels)-.5, -.5))
    ax.set_xticks(ticks, [f"{t:g}".replace("-", "−") for t in ticks])
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel(title, labelpad=2.5)
    ax.tick_params(axis="y", pad=3, length=0)

def key(sheet, x, y, handles, gap=1.1):
    sheet.fig.legend(handles=handles, ncol=len(handles), loc="center",
                     bbox_to_anchor=(x/WIDTH_MM, 1-y/sheet.h), borderpad=0,
                     fontsize=7.2, columnspacing=gap, handlelength=1, handletextpad=.4)

def mark(ax, x, y, color, marker, size=4.8):
    ax.plot(x, y, marker=marker, ms=size, color=color, ls="none",
            markeredgecolor="white", markeredgewidth=.5, zorder=4)

def segment(ax, y, x, lo, hi, color, marker, size):
    assert ax.get_xlim()[0] <= lo <= hi <= ax.get_xlim()[1]
    assert ax.get_ylim()[1] <= y <= ax.get_ylim()[0] and lo <= x <= hi
    ax.errorbar(x, y, xerr=[[x-lo], [hi-x]], color=color, linestyle="none",
                capsize=2.1, capthick=.68, elinewidth=.9, zorder=2)
    mark(ax, x, y, color, marker, size)

def zero(ax):
    ax.axvline(0, color="#617481", ls=(0, (2.6, 2.6)), lw=.7, zorder=1)

def labelled_pair(ax, i, values, style):
    if len(values) == 2:
        ax.plot(values, [i+.16]*2, color=LINK, lw=.95, zorder=2)
    for x, (color, marker) in zip(values, style):
        assert ax.get_xlim()[0] < x < ax.get_xlim()[1]
        mark(ax, x, i+.16, color, marker)
        ax.text(x, i-.08, f"{x:.3f}", ha="center", va="bottom", fontsize=7.1)

def gse7390():
    data = table("gse7390_exchange.csv", ["design", "operator", "rule"])
    assert all(k in data.index for k in product(("cv", "site"), OPS, RULES))
    return data


def supplement_figure():
    source = gse7390()
    titles = ("Selection in cross-validation", "Selection with held-out sites",
              "AUROC in cross-validation", "AUROC with held-out sites")
    sheet, axes = layout(titles, height=167, step=83, y0=16, plot_height=56)
    centers = (38.5, 123.5)
    styles = [p.dot(c, label, m) for (c, m), label in
              zip(ARM, ("Single exchange", "Double exchange"))]
    # Match interval scales across designs. AUROC differences are paired
    # to the run-voting arm of the same exchange operator.
    bound = .04
    ticks = (-.04, -.02, 0., .02, .04)
    for j, design in enumerate(("cv", "site")):
        stability, discrimination = axes[j], axes[j+2]
        data = source.loc[design]
        key(sheet, centers[j], 9, styles)
        key(sheet, centers[j], 13, [p.dot("#455A67", "Across seed banks"),
                                    p.dot("#455A67", "Across folds", "o", False)])
        key(sheet, centers[j], 94, styles)
        frame(stability, (-.03, 1.30), (0, .25, .5, .75, 1), NAMES, "")
        stability.spines["bottom"].set_bounds(0, 1)
        stability.set_xlabel("Jaccard similarity")
        stability.xaxis.set_label_coords(.53/1.33, -.125)
        frame(discrimination, (-1.06*bound, 1.60*bound), ticks, NAMES, "")
        discrimination.spines["bottom"].set_bounds(-bound, bound)
        discrimination.set_xlabel("Run voting minus comparator (95% CI)")
        discrimination.xaxis.set_label_coords(.3985, -.125)
        zero(discrimination)
        xcount = 1.176
        xauc = 1.352*bound
        sheet.text(74+j*85, 12.5, "Changes", 7.1, "center")
        sheet.text(74+j*85, 94, "AUROC", 7.1, "center")
        for ax in (stability, discrimination):
            for y in (3.5,):
                ax.axhline(y, color=GRID, lw=.6)
        for i, rule in enumerate(RULES):
            for k, op in enumerate(OPS):
                row = data.loc[op, rule]
                offset = i + (-.22 if k == 0 else .22)
                color, marker = ARM[k]
                if i < 4:
                    stability.plot([row.fold_J, row.seed_J], [offset, offset],
                                   color=LINK, lw=.85, zorder=2)
                    stability.plot(row.fold_J, offset, marker=marker, ms=4.2,
                                   mec=color, mfc="white", mew=.9, ls="none", zorder=4)
                    mark(stability, row.seed_J, offset, color, marker, 4.8)
                    stability.text(xcount, offset, f"{row.mean_replacements:.3f}",
                                   va="center", ha="center", fontsize=7.1)
                else:
                    assert row.seed_J == 1. and row.mean_replacements == 0.
                    assert row.fold_J == data.loc["single", rule].fold_J
                    assert row.auroc == data.loc["single", rule].auroc
                    if k == 0:
                        stability.plot(row.fold_J, i, marker="D", ms=4.15,
                                       mec="#455A67", mfc="white", mew=.9, ls="none")
                        stability.text(.875, i, "Fixed", va="center",
                                       ha="center", fontsize=7.05)
                        stability.text(xcount, i, "0", va="center",
                                       ha="center", fontsize=7.1)
                if i == 0:
                    assert row.run_minus == 0
                    if k == 0:
                        discrimination.text(-.56*bound, i, "Reference",
                                            va="center", ha="center", fontsize=7.1)
                else:
                    assert -bound <= row.low <= row.high <= bound
                    segment(discrimination, offset, row.run_minus,
                            row.low, row.high, color, marker, 3.3)
                discrimination.text(xauc, offset, f"{row.auroc:.4f}",
                                    va="center", ha="center", fontsize=7.1)
    export(sheet, axes, "S35")
