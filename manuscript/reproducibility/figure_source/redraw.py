"""Matched data panels for WrapEvoFS. Aggregate data only."""

from pathlib import Path
import sys, subprocess

def comparison(k):
    subprocess.run([sys.executable, '-B', str(Path(__file__).with_name("comparisons.py")), k, "--press"], check=True)

if __name__ == '__main__' and sys.argv[1:] and set(sys.argv[1:]) <= {'3', '5', '7'}:
    for k in sys.argv[1:]:
        comparison(k)
    raise SystemExit(0)
import json,hashlib
V=Path(__file__).resolve().parent
DATA=V/'data'
GA=DATA/'ga'
OUT=V/'plates'
QA=OUT/'qa'
QA.mkdir(exist_ok=True,parents=True)
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns
import estimation as e
import panels as p
# The general-purpose alignment audit is optional outside the study workspace.
# Without it the script checks equal spans directly in the artist geometry.
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    def require_matplotlib_panel_alignment(fig,axes,panel_ids,row_groups=(),column_groups=(),**kwargs):
        fig.canvas.draw()
        boxes=dict(zip(panel_ids,[a.get_position() for a in axes]))
        for groups,kind in [(row_groups,'row'),(column_groups,'column')]:
            for group in groups:
                vs=[boxes[k] for k in group]
                measure=(lambda v:[v.y0,v.height,v.width]) if kind=='row' else (lambda v:[v.x0,v.width])
                for box in vs[1:]:
                    np.testing.assert_allclose(measure(box),measure(vs[0]),atol=.0001)
p.DATA=DATA/'ampad'
T,O,B,L='#087E78','#D47D30','#547EB0','#89618D'
mpl.rcParams.update({"font.family":"Arial","font.size":7.5,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"wrap-illustrated","axes.unicode_minus":True,"xtick.major.size":2.4,"ytick.major.size":0})
from cmcrameri import cm
import ptitprince as pt

from matplotlib.colors import Normalize, ListedColormap, to_rgba
import marsilea.plotter as mp
# Shared scales use a restricted light range so the printed values stay legible.
SEQ=ListedColormap(cm.broc(np.linspace(.505,.739,256)))
DIVERGE=ListedColormap(cm.vik(np.linspace(.654,.346,257)))
T,O,B,L='#127E7A','#CC772B','#416EA1','#86639A'
def grid(ax,values,labels,lo,hi,cmap=None,size=7.55):
    arr=np.array(values,dtype=float)
    assert np.isfinite(arr).all() and arr.min()>=lo and arr.max()<=hi
    spec=mp.ColorMesh(arr,cmap=SEQ if cmap is None else cmap,vmin=lo,vmax=hi,
       annot=np.asarray(labels).astype(str),fmt='',annot_kws={'fontsize':size,'color':'black','va':'center','ha':'center'},
       linecolor='white',linewidth=1.35)
    spec.render(ax)
    ax.set_axis_off()
    assert len(ax.texts)==arr.size
def dots(ax,values,colors,maxval,size,offset=.17):
    z=np.asarray(values,dtype=float)
    index=np.broadcast_to(np.arange(len(colors)),z.shape)
    assert z.max()<=maxval and z.min()>0
    msh=mp.SizedMesh(z,color=index,cmap=ListedColormap(colors),norm=Normalize(0,len(colors)-1),
              size_norm=Normalize(0,maxval),sizes=(0,size),frameon=False,linewidth=0,legend=False)
    msh.render(ax)
    dots=ax.collections[0]
    xy=dots.get_offsets().copy()
    xy[:,0]-=offset
    dots.set_offsets(xy)
    np.testing.assert_allclose(dots.get_sizes(),z.ravel()/maxval*size)
    for (i,j),n in np.ndenumerate(z):
        ax.text(j+.72,i+.5,str(int(n)),fontsize=8,ha='center',va='center')
    ax.set_axis_off()
def kernels(entries):
    # PtitPrince uses Scott's rule, one maximum width per sample, no extrapolated tails.
    temp,ax=plt.subplots(figsize=(3,3))
    frame=pd.concat([pd.DataFrame({'auc':a,'row':f'{i:02d}'}) for i,a in enumerate(entries)],ignore_index=True)
    pt.half_violinplot(data=frame,x='auc',y='row',order=[f'{i:02d}' for i in range(len(entries))],
        color=T,orient='h',bw='scott',scale='width',width=1.,offset=0,cut=0,gridsize=400,
        inner=None,linewidth=0,ax=ax)
    assert len(ax.collections)==len(entries)
    curves=[]
    for i,(poly,ref) in enumerate(zip(ax.collections,entries)):
        x,y=poly.get_paths()[0].vertices.T
        keep=y<i-1e-14
        ix=np.argsort(x[keep])
        vals,depth=x[keep][ix],(i-y[keep][ix])*2
        vals,unique=np.unique(vals,return_index=True)
        depth=depth[unique]
        np.testing.assert_allclose([min(vals),max(vals),max(depth)],[min(ref),max(ref),1],atol=1e-10)
        curves.append((vals,depth))
    plt.close(temp)
    return curves
def half(ax,curve,y,h,interval,obs,col,mark='o'):
    x,f=curve
    lo,hi=interval
    assert ax.get_xlim()[0]<=x.min()<=lo<=obs<=hi<=x.max()<=ax.get_xlim()[1]
    assert np.all(np.diff(x)>0)
    ax.fill_between(x,y,y+h*f,color=to_rgba(col,.77),linewidth=0,zorder=2)
    ax.plot(x,y+h*f,color=col,lw=.62,zorder=3)
    ax.plot(obs,y+h*.2,marker=mark,ms=3.5,mfc='white',mec='#172F3C',mew=.68,lw=0,zorder=5)
def axis(ax,n,limits,ticks):
    ax.set_ylim(n-.5,-.5);ax.set_xlim(*limits)
    ax.set_yticks([])
    ax.set_xticks(ticks,['0' if z==0 else f'{z:.3f}'.rstrip('0').replace('-','−') for z in ticks])
    ax.axvline(0,ls=(0,(2.4,2.7)),lw=.65,color='#647B85',zorder=1)
    ax.tick_params(axis='x',pad=2)

def weighting(s,weights):
    s.panel('b','Adaptive minus RFECV-only',3,46,79,70)
    s.panel('c','Adaptive minus top-three medoid',88,46,79,70)
    boot=p.load('main','ampad_bootstrap')
    assert len(boot)==2000
    axes=[]
    for j,method in enumerate(p.METHODS):
        origin=3+j*85
        ax=s.ax(origin+24,55,43,51,'contrast-'+method);axes.append(ax)
        axis(ax,6,(-.11,.08),[-.10,-.05,0,.05])

        s.text(origin+73.5,51.2,'Δ AUROC',7.05,'center')
        draws=[boot['__'.join([br,cap,method,t])].values for br in p.BR for cap in p.CAP for t in ['pooled','equal_center']]
        curves=kernels(draws)
        for idx,br in enumerate(p.BR):
            for k,cap in enumerate(p.CAP):
                r=weights.loc[br,cap,'archived_'+method]
                y=2*idx+k
                s.text(origin+22.7,55+(y+.5)*51/6,p.CL[k],7.1,'right')
                for z,(kind,col,mark) in enumerate([('pooled',T,'o'),('equal_center',O,'D')]):
                    ci=[r[kind+'_ci_low'],r[kind+'_ci_high']]
                    obs=r[kind+'_difference']
                    np.testing.assert_allclose(np.quantile(draws[2*y+z],[.025,.975]),ci,rtol=0,atol=1e-12)
                    orient=2*z-1
                    half(ax,curves[2*y+z],y+orient*.04,orient*.383,ci,obs,col,mark)
                    s.text(origin+73.5,55+(y+.5)*51/6+orient*1.83,e.delta(obs,3),7.15,'center')
            if idx<2:ax.axhline(2*idx+1.5,color=p.GRID,lw=.45)
            s.text(origin+10.2,55+(2*idx+1)*51/6,p.BN[idx],7.1,'right')
    s.text(85,114.5,'Difference in AUROC',7.4,'center')
    s.legend(121,[Patch(fc=to_rgba(T,.77),label='Pooled participants (upper)'),Patch(fc=to_rgba(O,.77),label='Equal centre weights (lower)')])
    return axes
WIDTH_MM = 170
def save(s,num,rows=(),cols=(),subgroups=()):
    fig=s.fig
    fig.canvas.draw()
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text():assert t.get_fontsize()>=6.99,(t.get_text(),t.get_fontsize())
    ids=[a.get_label() for a in s.frames]
    require_matplotlib_panel_alignment(fig,axes=s.frames,panel_ids=ids,row_groups=list(rows),column_groups=list(cols),
       require_panel_labels=True,strict=True,json_out=QA/f'fig{num}_alignment.json')
    for i,group in enumerate(subgroups):
        names=[a.get_label() for a in group]
        require_matplotlib_panel_alignment(fig,axes=group,panel_ids=names,row_groups=[names],strict=True,json_out=QA/f'fig{num}_axes{i}.json')
    fig.savefig(OUT/f'fig{num}.pdf',metadata={'CreationDate':None,'Title':f'WrapEvoFS Figure {num}'})
    fig.savefig(OUT/f'fig{num}.svg',metadata={'Date':None,'Title':f'WrapEvoFS Figure {num}'})
    fig.savefig(OUT/f'fig{num}.png',dpi=360)
    assert abs(fig.get_figwidth()*25.4-WIDTH_MM)<1e-8
    fig.savefig(OUT/f'fig{num}.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)
    print('Figure',num,flush=True)
# Plot integrity: keep the full reference scale for every comparable facet.
ink='#203947'
gridline='#DEE6EA'
def forest(ax,lim,ticks,n,labels=None,zero=False):
    ax.set(xlim=lim,ylim=(n-.5,-.5))
    ax.spines[['top','right','left']].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_xticks(ticks,['0' if t==0 else f'{t:g}'.replace('-','−') for t in ticks])
    ax.set_yticks(range(n),labels if labels else ['']*n)
    ax.grid(axis='x',color=gridline,lw=.55)
    ax.tick_params(axis='y',pad=3,length=0)
    if zero:ax.axvline(0,color='#617481',ls=(0,(2.6,2.6)),lw=.77,zorder=1)
def interval(ax,y,est,lo,hi,col,marker='o',size=4.35):
    assert ax.get_xlim()[0]<=lo<=est<=hi<=ax.get_xlim()[1], (est,lo,hi)
    ax.plot([lo,hi],[y,y],color=col,lw=1.12,zorder=2)
    ax.plot(est,y,color=col,marker=marker,ms=size,markeredgewidth=.58,markeredgecolor='white',ls='none',zorder=4)
def f4():
    df,draws=e.load(DATA/'estimation')
    extra=pd.read_csv(DATA/'estimation'/'initial_rfe.csv').set_index(['branch','reference'])
    assert len(extra)==6 and (extra.delta_size==0).all()
    matched=[(0,'group_seed','Grouped initial panel'),(0,'rfe_matched','RF-RFE'),*e.ROWS[6:]]
    s=p.Sheet(149)
    s.panel('a','Panel size and AUROC',3,4,79,48)
    s.panel('b','Paired AUROC differences from Direct',88,4,79,48)
    s.panel('c','AUROC difference and panel size by comparator',3,57,164,89)
    a=s.ax(21,14,25,31,'features')
    u=s.ax(53,14,28,31,'AUROC')
    s.text(33.5,10.2,'Mean features',7.5,'center')
    s.text(67,10.2,'Mean AUROC',7.5,'center')
    forest(a,(-3,107),[0,50,100],3,p.BN)
    forest(u,(.819,.843),[.82,.83,.84],3)
    for i,br in enumerate(p.BR):
        for j,key in enumerate([e.PRIMARY,'direct']):
            r=df.loc[br,key]
            y=i+(j-.5)*.41
            col=[T,O][j]
            a.barh(y,r.mean_features,height=.29,color=col)
            a.text(r.mean_features+(4 if not j else -4),y,f'{r.mean_features:g}',ha='left' if not j else 'right',
                   va='center',fontsize=7.05,color=ink if not j else 'white',fontweight='bold')
            assert .819<r.auroc<.843
            u.plot(r.auroc,y,marker=['o','s'][j],color=col,ms=5.1,mec='white',mew=.55,zorder=4)
        u.plot([df.loc[br,e.PRIMARY].auroc,df.loc[br,'direct'].auroc],[i-.205,i+.205],lw=1,color='#93A9B4')
    s.fig.legend(handles=[p.dot(T,'WrapEvoFS'),p.dot(O,'Direct','s')],ncol=2,loc='center',bbox_to_anchor=(63/170,1-4/149),fontsize=7.25,handlelength=1,handletextpad=.45,columnspacing=1.0)
    b=s.ax(90,14,46,31,'direct')
    axis(b,3,(-.048,.025),[-.04,-.02,0,.02])
    s.text(113,10.2,'Paired bootstrap',7.5,'center')
    s.text(152,10.2,'Δ AUROC',7.45,'center')
    curves=kernels([draws[br].values for br in p.BR])
    for i,br in enumerate(p.BR):
        v=df.loc[br,'direct']
        half(b,curves[i],i+.31,-.65,(v.delta_ci_low,v.delta_ci_high),v.delta_auroc,T)
        pos=14+(i+.5)*31/3
        s.text(152,pos,e.delta(v.delta_auroc),8.05,'center')

    # Marsilea cross-layout after Zheng et al., Fig. 2d. A shared row
    # identifies one comparator in the effect and feature-count meshes.
    from matplotlib.patches import Rectangle
    import marsilea.plotter as mp
    groups=[('Native size',e.ROWS[:3]),('Run selection',e.ROWS[3:6]),('Size-matched',matched)]
    effects=[]; sizes=[]; labels=[]
    for family,rows in groups:
        for _,key,lab in rows:
            labels.append(lab)
            delta=[];count=[]
            for br in p.BR:
                if key in ('group_seed','rfe_matched'):
                    r=extra.loc[br,key]
                    delta.append(r.delta_auc)
                    count.append(df.loc[br,e.PRIMARY].mean_features-r.delta_size)
                else:
                    r=df.loc[br,key]
                    delta.append(r.delta_auroc)
                    count.append(r.mean_features)
            effects.append(delta); sizes.append(count)
    effects=np.asarray(effects)
    sizes=np.asarray(sizes)
    assert effects.shape==sizes.shape==(15,3) and sizes.max()<=80
    assert effects.min()>-.05 and effects.max()<.05
    # Symmetric colour map, with signed values readable without colour.
    cmap=LinearSegmentedColormap.from_list('signed',['#AD471F','#F6BE98','#F3F7F8','#80C6C4','#005A61'],257)
    y0=70.5; h=66
    x=46;w=120
    ax=s.ax(x,y0,w,h,'effect-and-size')
    mp.ColorMesh(effects,cmap=cmap,vmin=-.05,vmax=.05,linecolor='white',linewidth=1.3,annot=False).render(ax)
    mp.SizedMesh(sizes,color='#213E57',size_norm=Normalize(0,80),sizes=(0,107),
                 frameon=False,linewidth=0,legend=False).render(ax)
    collection=ax.collections[-1]
    coords=collection.get_offsets().copy()
    coords[:,0]-=.19
    collection.set_offsets(coords)
    collection.set_facecolors(['white' if abs(v)>.035 else '#213E57' for v in effects.ravel()])
    np.testing.assert_allclose(collection.get_sizes(),sizes.ravel()/80*107)
    ax.set_axis_off()

    for j,br in enumerate(p.BN):
        s.text(x+w*(j+.5)/3,66.2,br,7.65,'center')
    for i,lab in enumerate(labels):
        s.text(43.8,y0+(i+.5)*h/15,lab,7.3,'right')
        for j,val in enumerate(effects[i]):
            ax.text(j+.604,i+.5,e.delta(val),ha='center',va='center',fontsize=7.45,
                    color='white' if abs(val)>.035 else ink)

    for idx,(start,n,label) in enumerate([(0,3,'Native size'),(3,3,'Run selection'),(6,9,'Size-matched')]):
        y=y0+h*start/15
        s.fig.add_artist(Rectangle((3/170,1-(y+n*h/15)/149),1.55/170,n*h/15/149,
                            transform=s.fig.transFigure,fc=[B,L,T][idx],lw=0))
        s.fig.text(6/170,1-(y+n*h/30)/149,label.replace(' ','\n').replace('Size-matched','Size-\nmatched'),
                  fontsize=7.2,va='center',ha='left',color=ink,weight='bold')
    key=s.ax(55,141,32,2.1,'effect-scale')
    key.pcolormesh(np.linspace(-.05,.05,258),[0,1],np.linspace(-.05,.05,257)[None,:],
                   cmap=cmap,vmin=-.05,vmax=.05,edgecolors='face',linewidth=.3)
    key.set_axis_off()
    s.text(53,142,'−0.05',7.15,'right')
    s.text(89,142,'+0.05',7.15)
    s.text(71,145.5,'0',7.05,'center')
    s.text(3.2,142,'WrapEvoFS − comparator',7.4)
    s.text(104,142,'Mean features',7.3)
    for xx,n in zip([126,140,154],[8,40,80]):
        s.fig.add_artist(Line2D([xx/170],[1-142/149],marker='o',ls='none',ms=np.sqrt(n/80*107),
            color='#213E57',mew=0))
        s.text(xx+3,142,str(n),7.3)
    save(s,4,[['a','b']])

def centres(s,frame):
    # A single common scale preserves the centre comparison.
    ax=s.ax(26,9.5,139,27.5,'heldout')
    ax.set(xlim=(-.5,3.5),ylim=(.63,.87))
    ax.set_axisbelow(True)
    ax.set_yticks([.65,.70,.75,.80,.85])
    ax.grid(axis='y',color=gridline,lw=.5)
    ax.set_xticks(range(4),[f'{label}  (n = {int(frame.loc[key,p.BR[0]].n_heldout)})' for label,key in zip(p.CN,p.CENTERS)])
    ax.tick_params(length=0,pad=3)
    ax.spines['bottom'].set_visible(False)
    ax.set_ylabel('Held-out AUROC',labelpad=4)
    handles=[]
    for j,(br,col,marker) in enumerate(zip(p.BR,[T,O,B],['o','s','D'])):
        handles.append(p.dot(col,p.BN[j],marker))
        for i,key in enumerate(p.CENTERS):
            v=frame.loc[key,br].updated_auroc
            assert .63<v<.87
            ax.plot(i+(j-1)*.235,v,marker=marker,ms=5.7,mec='white',mew=.6,color=col)
    for i in [.5,1.5,2.5]:ax.axvline(i,color=gridline,lw=.48)
    s.fig.legend(handles=handles,loc='center',bbox_to_anchor=(135/170,1-4/s.h),ncol=3,fontsize=7.3,columnspacing=1.3,handlelength=1.1,handletextpad=.4)

def f6():
    frame=p.load('main','ampad_center_contrasts')
    assert len(frame)==48
    for col in ['updated_auroc','updated_ci_low','updated_ci_high','n_heldout']:
        assert frame.groupby(['center','branch'])[col].nunique().eq(1).all()
    frame=frame.drop_duplicates(['center','branch']).set_index(['center','branch'])
    weights=p.load('main','ampad_weighting').set_index(['branch','cap','comparator'])
    s=p.Sheet(125)
    s.panel('a','Adaptive selection across four held-out centres',3,4,164,39)
    centres(s,frame)
    axes=weighting(s,weights)
    save(s,6,[['b','c']],subgroups=[axes])

if __name__=='__main__':
    for k in sys.argv[1:] or ['3','4','5','6','7']:
        if k in ('3','5','7'):
            comparison(k)
        else:
            {'4':f4,'6':f6}[k]()
