"""TCGA figures from verified development banks and aggregate assessments only."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
import numpy as np
import pandas as pd

BRANCHES = ("svm_l1","xgboost","boruta_rf")
MAIN = "regret_constrained_medoid"
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    def require_matplotlib_panel_alignment(fig,axes,panel_ids,row_groups,column_groups,**kwargs):
        # Check row/column spans when the optional graphics audit is absent.
        fig.canvas.draw()
        boxes={k:a.get_position() for k,a in zip(panel_ids,axes)}
        for groups,coordinate in ((row_groups,"y0"),(column_groups,"x0")):
            for group in groups:
                spans=[(boxes[k].y0,boxes[k].height,boxes[k].width) if coordinate=="y0"
                       else (boxes[k].x0,boxes[k].width) for k in group]
                for span in spans[1:]:
                    np.testing.assert_allclose(span,spans[0],atol=1e-7)
BASE=Path(__file__).resolve().parent
OUT=BASE/'plates'
(OUT/'qa').mkdir(exist_ok=True,parents=True)

mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
    "font.size":7.6, "xtick.labelsize":7.2, "ytick.labelsize":7.3, "axes.labelsize":7.6,
    "axes.spines.right":False, "axes.spines.top":False, "axes.spines.left":False,
    "axes.linewidth":.54, "axes.edgecolor":"#4F5A59", "xtick.major.width":.55,
    "xtick.major.size":2.4, "ytick.major.size":0, "text.color":"black", "axes.labelcolor":"black",
    "xtick.color":"black","ytick.color":"black","legend.frameon":False,"svg.fonttype":"none",
    "pdf.fonttype":42, "svg.hashsalt":"adaptive-tcga", "figure.facecolor":"white",
    "savefig.facecolor":"white","lines.solid_capstyle":"round",
})
BN = ("SVM-L1", "XGBoost", "Boruta-RF")
T, O, GREY = "#007A78", "#C96B2F", "#546978"
PT, PO, PG, GRID = "#E5F3F1", "#F7DCBE", "#E8EEF2", "#DCE4E4"
W = 170


def mix(color, strength):
    return 1 - (1 - np.array(mpl.colors.to_rgb(color))) * np.clip(strength,0,1)


def dot(color, label, marker="o", edge="none", size=4.8):
    return Line2D([],[],color=color,marker=marker,markeredgecolor=edge,markeredgewidth=.8,
                  markersize=size,linestyle="none",label=label)


def square(color, label, edge="none"):
    return Patch(facecolor=color, edgecolor=edge, linewidth=.8, label=label)


class Sheet:
    def __init__(self, height):
        self.h, self.frames = height, {}
        self.f = plt.figure(figsize=(W/25.4,height/25.4))

    def text(self, x, y, s, size=7.6, ha="left"):
        self.f.text(x/W,1-y/self.h,s,ha=ha,va="center",fontsize=size)

    def ax(self,x,y,w,h,tag):
        return self.f.add_axes([x/W,1-(y+h)/self.h,w/W,h/self.h],label=tag)

    def head(self,letter,title,x,y,w,h):
        a=self.ax(x,y,w,h,letter)
        a.set_axis_off()
        a.text(0,1,letter,transform=a.transAxes,fontsize=11.3,fontweight="bold",va="center")
        self.text(x+5.7,y,title,9.1)
        self.frames[letter]=a

    def key(self,x,y,items,gap=1):
        self.f.legend(handles=items,ncol=len(items),loc="center",bbox_to_anchor=(x/W,1-y/self.h),
            handlelength=1.05,handletextpad=.35,columnspacing=gap,fontsize=7.25,borderaxespad=0)

    def save(self,name,rows=(),cols=()):
        qa=OUT/"qa"
        self.f.canvas.draw()
        labels=[]
        for text in self.f.findobj(Text):
            if text.get_visible() and text.get_text():
                assert text.get_fontsize() >= 7
                if text.get_fontweight() in (700,"bold") and text.get_text() in self.frames:
                    labels.append(text.get_text())
        assert sorted(labels)==sorted(self.frames)
        require_matplotlib_panel_alignment(self.f,axes=list(self.frames.values()),panel_ids=list(self.frames),
            row_groups=list(rows),column_groups=list(cols),require_panel_labels=True,strict=True,
            json_out=qa/f"{name}_alignment.json",overlay_svg=qa/f"{name}.alignment.svg")
        self.f.savefig(OUT/f"{name}.pdf",metadata={"CreationDate":None,"Title":"WrapEvoFS Figure 2"})
        self.f.savefig(OUT/f"{name}.svg",metadata={"Date":None,"Title":"WrapEvoFS Figure 2"})
        self.f.savefig(OUT/f"{name}.png",dpi=320)
        self.f.savefig(OUT/f"{name}.tiff",dpi=600,pil_kwargs={"compression":"tiff_lzw"})
        plt.close(self.f)
        print("Rendered",name,flush=True)


def frame(name):
    return pd.read_csv(BASE/"data"/"agreement"/(name+".csv"),float_precision="round_trip")


def shape(a,n,cols,rows):
    a.set(xlim=(0,len(cols)),ylim=(n,0))
    a.set_xticks(np.arange(len(cols))+.5,cols)
    a.set_yticks(np.arange(n)+.5,rows)
    a.tick_params(axis="x",length=0,labeltop=True,labelbottom=False,pad=3.2)
    for spine in a.spines.values():
        spine.set_visible(False)


def tile(a,i,j,fill,label,size=7.6):
    a.add_patch(Rectangle((j,i),1,1,facecolor=fill,edgecolor="white",lw=1.1))
    a.text(j+.5,i+.50,label,ha="center",va="center",fontsize=size,color="white" if fill==T else "#193143",fontweight="bold" if fill==T else "normal")


def guides(a, ticks, y, names, xlim):
    a.set_xlim(*xlim)
    a.set_yticks(y,names)
    a.set_xticks(ticks)
    a.set_axisbelow(True)
    a.grid(axis="x",color=GRID,linewidth=.45)


def strip(a, values, y, color, width=.24):
    # Spread along the categorical axis only. The measured coordinate stays fixed.
    values=np.sort(np.asarray(values))
    offsets=np.array([0,-1,1,-2,2,-3,3,-4,4,-5,5,-6,6,-7,7,-8,8,-9,9,-10,10])
    slots=[]
    span=np.ptp(a.get_xlim())
    for i,v in enumerate(values):
        occupied={offset for other,offset in zip(values[:i],slots) if v-other < .029*span}
        slots.append(next(k for k in offsets if k not in occupied))
    dy=np.asarray(slots)*min(.14,width/max(1,np.abs(slots).max()))
    a.scatter(values,y+dy,s=10,facecolor=mix(color,.44),edgecolor=color,lw=.44,zorder=3)
    a.scatter(values.mean(),y,marker="D",s=17,color="black",edgecolor="white",lw=.35,zorder=4)
    return values.mean()


def figure2():
    cand,banks,pairs=(frame(n) for n in ("tcga_candidates","banks","fold_contrasts"))
    f=Sheet(148)
    f.head("a","Which runs qualified for voting?",3,5,79,60)
    f.head("b","When did voting change the panel?",88,5,79,60)
    f.head("c","Within-bank and across-fold agreement",3,78,79,59)
    f.head("d","Change in agreement across folds",88,78,79,59)
    a=f.ax(20,16,60.7,39,"eligible")
    a.axvspan(0,.01,color=PT,lw=0)
    a.axvline(.01,color=T,lw=.78,ls=(0,(3,2)))
    levels=sorted(cand.jaccard_distance_to_highest.unique())
    assert len(cand)==150 and len(levels)==5
    assert (cand.eligible==(cand.absolute_regret<=.01)).all()
    assert cand.selected.sum()==30 and (cand.selected<=cand.eligible).all()
    # Runs at the origin are reported separately. Every other candidate is
    # shown once. Allow only vertical offsets within its distance category.
    origin=cand.loc[cand.jaccard_distance_to_highest==0]
    assert len(origin)==52 and origin.selected.sum()==23 and (origin.absolute_regret==0).all()
    excluded=cand[~cand.eligible]
    assert len(excluded)==48
    f.text(31,11.1,'102 eligible',7.55,'center')
    f.text(63,11.1,'48 outside tolerance',7.55,'center')
    a.set(xlim=(-.0016,.041),ylim=(-.51,4.53))
    # Non-uniform row heights leave enough room for the largest group.
    yy=[.02,1.30,2.63,3.46,4.21]
    for y in [.52,2.14,3.02,3.92]:
        a.axhline(y,color='#DCE6EA',lw=.5,zorder=0)
    for i,v in enumerate(levels[1:],1):
        rows=cand.loc[cand.jaccard_distance_to_highest==v].sort_values(['absolute_regret','selected'])
        used=[]
        # Separate overlapping symbols in final point units.
        for r in rows.itertuples():
            gap=r.absolute_regret
            xpt=gap*60.7/25.4*72/.0426
            radius=1.8 if r.selected else 1.18
            for idx in range(100):
                dy=((-1)**idx)*((idx+1)//2)*.34
                if all((xpt-x0)**2+(dy-y0)**2>=(radius+r0+.24)**2 for x0,y0,r0 in used):break
            else:raise RuntimeError('Candidate stack too high')
            used.append((xpt,dy,radius))
            y=yy[i]+dy*5.04/(39/25.4*72)
            assert abs(y-yy[i])<(.77 if i==1 else .40),(v,dy,gap)
            col='#142D42' if r.selected else (T if r.eligible else O)
            a.plot(gap,y,marker='D' if r.selected else 'o',ms=3.2 if r.selected else 2.36,
                   mfc=col,mec='white',mew=.25,alpha=1 if r.selected else .82,lw=0,zorder=4 if r.selected else 3)
    a.plot(0,yy[0],marker='D',ms=4.7,color='#142D42',zorder=4)
    a.text(.0119,yy[0],"52 runs at zero, 23 selected",ha="left",va="center",fontsize=7.25)
    a.set_yticks(yy,[f"{x:.3f}" for x in levels])
    a.set_xticks(np.arange(5)/100,["0","0.01","0.02","0.03","0.04"])
    a.set(ylabel="Jaccard distance (categories)",xlabel="Development AUROC gap")
    f.key(44,69,[dot(T,"Eligible"),dot(O,"Outside tolerance"),dot('#142D42',"Selected","D",size=4)])
    b=f.ax(109.4,16,57.4,47.5,"bank-decisions")
    rr=[(r,v) for r in (1,2) for v in BRANCHES]
    shape(b,6,[f"F{i}" for i in range(1,6)],[f"{BN[BRANCHES.index(br)]}  R{r}" for r,br in rr])
    # Cell labels count eligible runs, whereas colour describes the choice
    # across distinct panels. Repeated copies alone create no alternative.
    audit=frame("eligible_panels").set_index("condition")
    assert audit.index.is_unique
    assert len(banks)==len(audit)==30
    assert (audit.eligible_runs==1).sum()==5
    assert (audit.eligible_panels==1).sum()==11
    assert (audit.eligible_panels>1).sum()==19
    assert (audit.run_vote!=audit.best).sum()==7
    for z in banks.itertuples():
        record=audit.loc[f"tcga__{z.outer_repeat}__{z.outer_fold}__{z.branch}"]
        assert record.eligible_runs==z.eligible_pool_size
        assert record.best==z.highest_run_id and record.run_vote==z.selected_run_id
        assert (record.best!=record.run_vote)==z.selected_differs_highest
        assert record.eligible_panels>1 or not z.selected_differs_highest
        color=PO if record.eligible_panels==1 else (T if z.selected_differs_highest else PG)
        tile(b,rr.index((z.outer_repeat,z.branch)),z.outer_fold-1,color,z.eligible_pool_size,8.4)
    b.axhline(3,lw=2.8,color="white")
    f.key(128,69,[square(PO,"One panel (11)"),square(PG,"Retained (12)"),square(T,"Changed (7)")],.78)
    c=f.ax(20,91,49.5,39.5,"overlap")
    d=f.ax(105.5,91,49.5,39.5,"differences")
    guides(c,[0,.25,.5,.75,1],[.5,2.75,5],BN,(-.04,1.04))
    guides(d,[-.6,-.3,0,.3,.6],[.5,2.75,5],BN,(-.64,.64))
    c.set_xticklabels(["0","0.25","0.5","0.75","1"])
    d.axvline(0,lw=.7,color=GREY,zorder=1)
    for ax in (c,d):
        ax.set_ylim(5.99,-.47)
        for loc in (1.62,3.87):
            ax.axhline(loc,color=GRID,lw=.6,zorder=0)
    for j,br in enumerate(BRANCHES):
        p=pairs[pairs.branch==br]
        within=banks.loc[banks.branch==br,"within_bank_jaccard"]
        for k,vals in enumerate((within,p[MAIN])):
            y=j*2.25+k
            value=strip(c,vals,y,(O,T)[k],.34)
            c.text(1.04,y,f"{value:.3f}",transform=c.get_yaxis_transform(),va="center",fontsize=7.3)
        for k,m in enumerate(("rfecv_only","group_seed")):
            y=j*2.25+k
            vals=p[MAIN]-p[m]
            assert vals.abs().max()<.60
            value=strip(d,vals,y,(O,T)[k],.34)
            d.text(1.025,y,f"{value:+.4f}".replace("-","−"),transform=d.get_yaxis_transform(),va="center",fontsize=7.3)
    f.f.canvas.draw()
    require_matplotlib_panel_alignment(f.f,axes=[c,d],panel_ids=['overlap','differences'],
        row_groups=[['overlap','differences']],column_groups=[],strict=True,
        json_out=OUT/'qa/fig2_axes0.json')
    c.set_xlabel("Jaccard similarity")
    d.set_xlabel("WrapEvoFS − comparator Jaccard")
    f.key(43,85.3,[dot(O,"Within bank"),dot(T,"Across folds"),dot("black","Mean","D",size=3.7)],.81)
    f.key(129,85.3,[dot(O,"vs RFECV"),dot(T,"vs grouped initial panel"),dot("black","Mean","D",size=3.7)],.81)
    f.save("fig2" ,[["a","b"],["c","d"]],[["a","c"],["b","d"]])


if __name__=="__main__":
    figure2()
