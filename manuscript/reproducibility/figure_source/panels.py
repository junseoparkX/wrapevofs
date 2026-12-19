from pathlib import Path
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

T,O,G = "#15857F","#D58B44","#586C78"
GRID,PALE = "#D7E1E5","#F2F6F7"
BR = ("svm_l1","xgboost","boruta_rf")
BN = ("SVM-L1","XGBoost","Boruta-RF")
CENTERS = ("emory","mayo","mount_sinai","rush")
CN = ("Emory","Mayo","Mount Sinai","Rush")
CAP = ("low","reference")
CL = ("Small","Reference")
METHODS = ("rfecv_only","locked_medoid")
MN = ("RFECV-only","Top-three medoid")
FULL = ("Small-cap","Reference-cap")
CO = ("#B4DBD7","#F1D5B9")
mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
    "font.size":7.6, "xtick.labelsize":7.2, "ytick.labelsize":7.3, "axes.labelsize":7.6,
    "axes.spines.right":False, "axes.spines.top":False, "axes.spines.left":False,
    "axes.linewidth":.54, "axes.edgecolor":"#4F5A59", "xtick.major.width":.55,
    "xtick.major.size":2.4, "ytick.major.size":0, "text.color":"black", "axes.labelcolor":"black",
    "xtick.color":"black","ytick.color":"black","legend.frameon":False,"svg.fonttype":"none",
    "pdf.fonttype":42,"svg.hashsalt":"adaptive-ampad-22","figure.facecolor":"white",
    "savefig.facecolor":"white","lines.solid_capstyle":"round",
})


def check(value,message):
    if not value:
        raise ValueError(message)


def load(folder,name):
    return pd.read_csv(DATA/folder/(name+".csv"),float_precision="round_trip")


def signed(v,n=3):
    return f"{v:+.{n}f}".replace("-","−")


def dot(color,name,mark="o",filled=True):
    return Line2D([],[],marker=mark,markeredgewidth=.85,ms=4.5,markeredgecolor=color,
                  markerfacecolor=color if filled else "white",ls="none",label=name)


class Sheet:
    def __init__(self,h):
        self.h = h
        self.fig = plt.figure(figsize=(170/25.4,h/25.4))
        self.frames = []

    def text(self,x,y,s,size=7.5,ha="left"):
        self.fig.text(x/170,1-y/self.h,s,va="center",ha=ha,fontsize=size)

    def ax(self,x,y,w,h,name):
        return self.fig.add_axes([x/170,1-(y+h)/self.h,w/170,h/self.h],label=name)

    def panel(self,letter,title,x,y,w,h):
        ax = self.ax(x,y,w,h,letter)
        ax.set_axis_off()
        ax.text(0,1,letter,transform=ax.transAxes,fontweight="bold",fontsize=11.3,va="center")
        self.text(x+5.7,y,title,9.1)
        self.frames.append(ax)

    def legend(self,y,handles):
        self.fig.legend(handles=handles,ncol=len(handles),loc="center",bbox_to_anchor=(.5,1-y/self.h),
                        fontsize=7.3,columnspacing=1.9,handlelength=1.2,handletextpad=.42)

def forest(ax,n,limits,ticks,labels=(),zero=False):
    ax.set(xlim=limits,ylim=(n-.5,-.5))
    ax.set_xticks(ticks)
    ax.set_yticks(range(n),labels if labels else [""]*n)
    ax.set_axisbelow(True)
    ax.grid(axis="x",lw=.43,color=GRID)
    ax.tick_params(axis="y",pad=3)
    if zero:
        ax.axvline(0,color=G,lw=.7,zorder=1)


def banks():
    data = load("main","objective")
    check(len(data)==24 and not data.duplicated(["Center","Branch","Cap"]).any(),"comparison rows")
    for key in ("updated_feature_count","updated_distinct_masks","updated_lock_score","updated_regret"):
        check(data.groupby(["Center","Branch"])[key].nunique().eq(1).all(),"linked fit drift")
    return data.set_index(["Branch","Center","Cap"])


