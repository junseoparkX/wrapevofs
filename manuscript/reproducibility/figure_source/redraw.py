"""Matched data panels for WrapEvoFS. Aggregate data only."""
from pathlib import Path
import sys,json,hashlib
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
    xx=np.sort(np.r_[x,lo,hi])
    yy=y+h*np.interp(xx,x,f)
    ax.fill_between(xx,y,yy,color=to_rgba(col,.22),linewidth=0,zorder=2)
    ax.fill_between(xx,y,yy,where=(xx>=lo)&(xx<=hi),color=to_rgba(col,.84),linewidth=0,zorder=3)
    ax.plot(xx,yy,color=col,lw=.55,zorder=4)
    ax.plot(obs,y+h*.20,marker=mark,ms=3.3,mfc='white',mec='#172F3C',mew=.65,lw=0,zorder=5)
def axis(ax,n,limits,ticks):
    ax.set_ylim(n-.5,-.5);ax.set_xlim(*limits)
    ax.set_yticks([])
    ax.set_xticks(ticks,['0' if z==0 else f'{z:.3f}'.rstrip('0').replace('-','−') for z in ticks])
    ax.axvline(0,ls=(0,(2.4,2.7)),lw=.65,color='#647B85',zorder=1)
    ax.tick_params(axis='x',pad=2)

def paired_ga(s,co,rec,sm,names,arms,budgets,tags,palette):
    s.panel('c','Paired AUROC differences',3,63,79,66)
    s.panel('d','Recovery of the exhaustive choice',88,63,79,66)
    a=s.ax(20.5,71,60,48,'paired')
    axis(a,4,(-.0102,.0102),[-.01,-.005,0,.005,.01])
    a.set_yticks(range(4),tags)
    a.set_xlabel('Full GA minus comparator')
    values=[]
    # Saved aggregate bootstrap metrics only. Verify every point and both bounds.
    path=GA/'aggregate.npz'
    with np.load(path,allow_pickle=False) as arc:
        for k,tag in enumerate(budgets):
            keys=[key for key in arc if key.endswith('__'+tag+'_ga')]
            assert len(keys)==6
            for i,arm in enumerate(arms[1:]):
                d=np.mean([arc[key][0]-arc[key[:-2]+arm][0] for key in keys],axis=0)
                row=co.loc[(tag+'_ga',tag+'_'+arm)]
                np.testing.assert_allclose([d[0],*np.quantile(d[1:],[.025,.975])],[row.delta_auc,row.lower,row.upper],rtol=0,atol=1e-12)
                if k<3:values.append(d)
                else:assert np.array_equal(d,np.zeros(2001))
    curves=kernels([d[1:] for d in values])
    for j,(d,curve) in enumerate(zip(values,curves)):
        k,i=divmod(j,3)
        half(a,curve,k+(i-1)*.303+.122,-.258,np.quantile(d[1:],[.025,.975]),d[0],palette[i+1],['s','^','D'][i])
    for y in [.5,1.5,2.5]:a.axhline(y,lw=.45,color=p.GRID,zorder=0)
    a.plot(0,3,'o',color='#35515F',ms=4.2)
    a.text(.00092,3,'All differences = 0',va='center',fontsize=7.35)
    b=s.ax(105.5,71,60,48,'matches')
    vals=[[rec.at[tag+'_'+arm,'final_matches'] for arm in arms] for tag in budgets]
    assert all(sm.at[tag+'_'+arm,'same_as_exhaustive']==vals[i][j] for j,arm in enumerate(arms) for i,tag in enumerate(budgets))
    dots(b,vals,palette,30,412,.155)
    for j,lab in enumerate(['Full GA','Uniform','No cross.','No mut.']):s.text(105.5+(j+.5)*15,68.2,lab,7.05,'center')
    for i,lab in enumerate(tags):s.text(104,77+i*12,lab,7.3,'right')
    s.text(135.5,124,'Matching final panels (out of 30)',7.4,'center')
    s.legend(136,[p.dot(c,l,m) for c,l,m in zip(palette,names,'os^D')])
    return a,b
def weighting(s,weights):
    s.panel('b','Adaptive minus RFECV-only',3,59,79,79)
    s.panel('c','Adaptive minus top-three medoid',88,59,79,79)
    boot=p.load('main','ampad_bootstrap')
    assert len(boot)==2000
    axes=[]
    for j,method in enumerate(p.METHODS):
        origin=3+j*85
        ax=s.ax(origin+24,69,43,55,'contrast-'+method);axes.append(ax)
        axis(ax,6,(-.11,.08),[-.10,-.05,0,.05])
        ax.set_xlabel('Difference in AUROC')
        s.text(origin+73.5,65,'Δ AUROC',7.05,'center')
        draws=[boot['__'.join([br,cap,method,t])].values for br in p.BR for cap in p.CAP for t in ['pooled','equal_center']]
        curves=kernels(draws)
        for idx,br in enumerate(p.BR):
            for k,cap in enumerate(p.CAP):
                r=weights.loc[br,cap,'archived_'+method]
                y=2*idx+k
                s.text(origin+22.7,69+(y+.5)*55/6,p.CL[k],7.1,'right')
                for z,(kind,col,mark) in enumerate([('pooled',T,'o'),('equal_center',O,'D')]):
                    ci=[r[kind+'_ci_low'],r[kind+'_ci_high']]
                    obs=r[kind+'_difference']
                    np.testing.assert_allclose(np.quantile(draws[2*y+z],[.025,.975]),ci,rtol=0,atol=1e-12)
                    orient=2*z-1
                    half(ax,curves[2*y+z],y+orient*.04,orient*.383,ci,obs,col,mark)
                    s.text(origin+73.5,69+(y+.5)*55/6+orient*1.92,e.delta(obs,3),7.15,'center')
            if idx<2:ax.axhline(2*idx+1.5,color=p.GRID,lw=.45)
            s.text(origin+10.2,69+(2*idx+1)*55/6,p.BN[idx],7.1,'right')
    s.legend(141,[Patch(fc=T,label='Pooled participants (upper)'),Patch(fc=O,label='Equal centre weights (lower)')])
    return axes
def counts(s,d):
    s.panel('a','Selected features by centre and screen',3,5,164,49)
    names=['Small','Reference','Adaptive']
    col=['#D48B43','#66809E',T]
    axes=[]
    for j,br in enumerate(p.BN):
        left=21+j*49
        s.text(left+23,12,br,7.95,'center')
        for k,lab in enumerate(names):
            s.text(left+(k+.5)*46/3,18,lab,7.05,'center')
        ax=s.ax(left,22,46,34,'cap-'+str(j))
        axes.append(ax)
        cells=[]
        for i,ctr in enumerate(p.CN):
            if j==0:s.text(19,22+(i+.5)*8.5,ctr,7.1,'right')
            small,ref=[d.loc[br,ctr,cap] for cap in p.FULL]
            cells.append([small.original_feature_count,ref.original_feature_count,small.updated_feature_count])
        dots(ax,cells,col,84,400,.155)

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
def f3():
    df,draws=e.load(DATA/'estimation')
    extra=pd.read_csv(DATA/'estimation'/'initial_rfe.csv').set_index(['branch','reference'])
    assert len(extra)==6 and (extra.delta_size==0).all()
    matched=[(0,'group_seed','Grouped initial panel'),(0,'rfe_matched','RF-RFE'),*e.ROWS[6:]]
    s=p.Sheet(175)
    s.panel('a','Panel size and discrimination',3,4,79,55)
    s.panel('b','Paired differences from Direct',88,4,79,55)
    s.panel('c','AUROC difference by comparator and screening method',3,68,164,102)
    a=s.ax(21,16,25,35,'features')
    u=s.ax(53,16,28,35,'AUROC')
    s.text(33.5,12,'Mean features',7.5,'center')
    s.text(67,12,'AUROC (95% CI)',7.5,'center')
    forest(a,(-3,107),[0,50,100],3,p.BN)
    forest(u,(.797,.863),[.8,.83,.86],3)
    for i,br in enumerate(p.BR):
        for j,key in enumerate([e.PRIMARY,'direct']):
            r=df.loc[br,key]
            y=i+(j-.5)*.41
            col=[T,O][j]
            a.barh(y,r.mean_features,height=.29,color=col)
            a.text(r.mean_features+(4 if not j else -4),y,f'{r.mean_features:g}',ha='left' if not j else 'right',
                   va='center',fontsize=7.05,color=ink if not j else 'white',fontweight='bold')
            interval(u,y,r.auroc,r.auroc_ci_low,r.auroc_ci_high,col,['o','s'][j])
    s.fig.legend(handles=[p.dot(T,'WrapEvoFS'),p.dot(O,'Direct','s')],ncol=2,loc='center',bbox_to_anchor=(42/170,1-60/175),fontsize=7.25,handlelength=1,handletextpad=.45)
    b=s.ax(90,16,46,35,'direct')
    axis(b,3,(-.048,.025),[-.04,-.02,0,.02])
    s.text(113,12,'Paired bootstrap',7.5,'center')
    s.text(152,12,'Δ AUROC [95% CI]',7.45,'center')
    curves=kernels([draws[br].values for br in p.BR])
    for i,br in enumerate(p.BR):
        v=df.loc[br,'direct']
        half(b,curves[i],i+.31,-.65,(v.delta_ci_low,v.delta_ci_high),v.delta_auroc,T)
        pos=16+(i+.5)*35/3
        s.text(152,pos-1.94,e.delta(v.delta_auroc),8.1,'center')
        s.text(152,pos+2.1,f'[{e.delta(v.delta_ci_low)}, {e.delta(v.delta_ci_high)}]',7.1,'center')
    b.set_xlabel('WrapEvoFS minus Direct')
    axs=[]
    for i,br in enumerate(p.BR):
        left=34+45.6*i
        s.text(left+20.1,76,p.BN[i],8.1,'center')
        ax=s.ax(left,80,40.2,80,'contrast-'+br)
        axs.append(ax)
        forest(ax,(-.034,.074),[-.03,0,.03,.06],18,zero=True)
        for j,(start,label,subset) in enumerate([(0,'Native size',e.ROWS[:3]),(4,'Run selection',e.ROWS[3:6]),(8,'Size-matched',matched)]):
            ax.axhspan(start-.39,start+.39,color='#EEF3F5',lw=0,zorder=0)
            if i==0:
                s.fig.text(3/170,1-(80+(start+.5)*80/18)/175,label,weight='bold',color=ink,va='center',fontsize=7.6)
            for k,(_,key,lab) in enumerate(subset):
                y=start+1+k
                if i==0:s.text(5,80+(y+.5)*80/18,lab,7.1)
                if key in ('group_seed','rfe_matched'):
                    v=extra.loc[br,key]
                    interval(ax,y,v.delta_auc,v.lower,v.upper,T,'s',4.5)
                    continue
                v=df.loc[br,key]
                interval(ax,y,v.delta_auroc,v.delta_ci_low,v.delta_ci_high,[B,L,T][j],['o','D','s'][j],3.65 if j==1 else 4.5)
    s.text(99.7,170,'WrapEvoFS minus comparator (95% CI)',7.65,'center')
    save(s,3,[['a','b']],subgroups=[axs])
def trajectories(s,sm,arms,budgets,tags,palette):
    axes=[]
    for j,(field,lab,lim,ticks) in enumerate([('mean_oof_auc','Out-of-fold AUROC',(.823,.8282),[.823,.824,.825,.826,.827,.828]),('across_fold_jaccard','Jaccard across training folds',(.346,.393),[.35,.36,.37,.38,.39])]):
        left=3+85*j
        s.panel('ab'[j],lab,left,5,79,47)
        ax=s.ax(left+14,12,62,35,field)
        axes.append(ax)
        ax.set(xlim=(-.24,3.27),ylim=lim)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=gridline,lw=.52)
        ax.set_xticks(range(4),tags)
        ax.set_yticks(ticks)
        ax.set_xlabel('Population size × generations')
        for i,arm in enumerate(arms):
            y=np.array([sm.at[q+'_'+arm,field] for q in budgets])
            x=np.arange(4,dtype=float)
            x[:3]+=(i-1.5)*.087
            sns.lineplot(x=x,y=y,ax=ax,color=palette[i],linewidth=1.18 if i==0 else .88,
                         estimator=None,errorbar=None,legend=False,linestyle=['-','--','-.',':'][i])
            ax.scatter(x[:3],y[:3],marker=['o','s','^','D'][i],color=palette[i],s=24,edgecolor='white',linewidth=.55,zorder=5)
        assert sm.loc[[budgets[-1]+'_'+arm for arm in arms],field].nunique()==1
        ax.scatter([3],y[-1:],color=ink,s=23,edgecolor='white',lw=.55,zorder=6)

    return axes
def centres(s,frame):
    axs=[]
    labs=[f'{n}  ({int(frame.loc[key,p.BR[0]].n_heldout)})' for n,key in zip(p.CN,p.CENTERS)]
    for j,br in enumerate(p.BR):
        left=32+j*46.2
        s.text(left+20.7,12,p.BN[j],8,'center')
        ax=s.ax(left,15.2,41.4,29,'heldout-'+br)
        axs.append(ax)
        forest(ax,(.495,.965),[.5,.6,.7,.8,.9],4,labs if j==0 else [])
        for i,key in enumerate(p.CENTERS):
            r=frame.loc[key,br]
            interval(ax,i,r.updated_auroc,r.updated_ci_low,r.updated_ci_high,T,'o',5.1)
    s.text(98.8,53,'Held-out macro AUROC (95% CI)',7.55,'center')
    return axs
def diversity(s,vals,d):
    ax=s.ax(42,69,121,24,'diversity')
    ax.set(ylim=(2.5,-.5),xlim=(0,12))
    ax.set_yticks(range(3),['Original, small cap','Original, reference cap','Adaptive'])
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    cols=[cm.oslo_r(z) for z in (.13,.29,.48,.65,.83)]
    for i,row in enumerate(vals):
        x=0
        for j,num in enumerate(row):
            if num:
                ax.barh(i,num,.72,left=x,color=cols[j],ec='white',lw=.7)
                ax.text(x+num/2,i,str(num),va='center',ha='center',fontsize=7.6,weight='bold',color='white' if j>=2 else ink)
                x+=num
        assert x==12
    handles=[Patch(fc=c,label=str(i+1)) for i,c in enumerate(cols)]
    s.fig.legend(handles=handles,ncol=5,loc='center',bbox_to_anchor=(114/170,1-98/162),fontsize=7.2,handletextpad=.45,handlelength=1.35,columnspacing=1.6)
    s.text(77,98,'Distinct panels',7.4,'right')
def f4():
    sm=pd.read_csv(GA/'summary.csv').query('branch=="equal_mean"').set_index('method')
    co=pd.read_csv(GA/'contrasts.csv').query('branch=="equal_mean"').set_index(['method','reference'])
    rec=pd.read_csv(GA/'exploratory_recovery.csv').query('branch=="equal_mean"').set_index('method')
    budgets=['4x3','8x5','16x10','32x20']
    tags=[z.replace('x',' × ') for z in budgets]
    arms=['ga','uniform','no_cross','no_mut']
    names=['Full GA','Uniform search','No crossover','No mutation']
    palette=[T,O,B,L]
    s=p.Sheet(141)
    tracks=trajectories(s,sm,arms,budgets,tags,palette)
    a,b=paired_ga(s,co,rec,sm,names,arms,budgets,tags,palette)
    save(s,4,[['a','b'],['c','d']],[['a','c'],['b','d']],[tracks,[a,b]])
def f5():
    frame=p.load('main','ampad_center_contrasts')
    assert len(frame)==48
    for col in ['updated_auroc','updated_ci_low','updated_ci_high','n_heldout']:
        assert frame.groupby(['center','branch'])[col].nunique().eq(1).all()
    frame=frame.drop_duplicates(['center','branch']).set_index(['center','branch'])
    weights=p.load('main','ampad_weighting').set_index(['branch','cap','comparator'])
    s=p.Sheet(146)
    s.panel('a','Adaptive selection across four held-out centres',3,5,164,46)
    sites=centres(s,frame)
    axes=weighting(s,weights)
    save(s,5,[['b','c']],subgroups=[sites,axes])
def f6():
    d=p.banks()
    totals=p.load('main','cross_lock').set_index(['candidate_bank','locking_rule'])
    s=p.Sheet(162)
    subplots=counts(s,d)
    cnts=[]
    for j in range(3):
        prefix='updated_' if j==2 else 'original_'
        obs=[int(d.loc[br,c,p.FULL[min(j,1)]][prefix+'distinct_masks']) for br in p.BN for c in p.CN]
        cnts.append([obs.count(k) for k in range(1,6)])
    s.panel('b','Centre–screen combinations by number of distinct panels in five runs',3,64,164,38)
    vals=np.asarray(cnts)
    assert (vals.sum(axis=1)==12).all()
    diversity(s,vals,d)
    s.panel('c','Change in development AUROC',3,108,80,45)
    s.panel('d','Largest gap to the best candidate',87,108,80,45)
    left=s.ax(20,113,59,28,'score_change')
    p.forest(left,3,(-.059,.032),[-.05,-.025,0,.025],p.BN,True)
    for i,b in enumerate(p.BN):
        for ci,cap in enumerate(p.FULL):
            data=[d.loc[b,c,cap].score_difference for c in p.CN]
            assert -.059<=min(data)<=max(data)<=.032
            left.scatter(data,i+(ci-.5)*.40+np.linspace(-.11,.11,4),marker=['o','s'][ci],
                         color=['white',O][ci],edgecolor=O,s=16,lw=.8)
    left.set_xlabel('Adaptive minus original')
    right=s.ax(109,113,48,28,'maximum_regret')
    p.forest(right,2,(-.001,.021),[0,.01,.02],['Original','Adaptive'])
    right.axvline(.01,ls=(0,(3,2)),lw=.8,color=p.G)
    for i,source in enumerate(('original_objective','updated_objective')):
        for j,rule in enumerate(('original_top_three','regret_constrained')):
            r=totals.loc[source,rule]
            assert r.conditions==[24,12][i]
            x=r.maximum_selected_regret
            y=i+[-.21,.21][j]
            right.plot(x,y,marker=['o','D'][j],color=[O,T][j],ls='none',ms=4.5)
            right.text(x+.0016 if x<.01 else x-.0011,y,f'{x:.4f}',ha='left' if x<.01 else 'right',va='center',fontsize=7.1)
    right.set_xlabel('Maximum AUROC gap')
    for x,handles in [(43,[p.dot(O,'Small cap','o',False),p.dot(O,'Reference cap','s')]),(128,[p.dot(O,'Top-three','o'),p.dot(T,'Regret rule','D')])]:
        s.fig.legend(handles=handles,ncol=2,loc='center',bbox_to_anchor=(x/170,1-157/162),fontsize=7.25,columnspacing=1,handletextpad=.4,handlelength=1)

    save(s,6,[['c','d']],subgroups=[subplots])
def f7():
    """Disjoint five-run banks. Only the supplied, tie-corrected estimates are plotted."""
    table=pd.read_csv(DATA/'corrected_summary.csv',float_precision='round_trip').set_index(['screen','rule'])
    assert table.index.is_unique and len(table)==20
    overall=table.loc['all']
    rules=['run','mode','unique','best','start']
    tags=['Run voting','Most frequent','Distinct panels','Highest score','Initial panel']
    assert overall.loc['start','seed_J']==1 and overall.loc['start','exact_match']==1
    s=p.Sheet(133)
    for letter,title,x,y in [('a','Exact matches across seed banks',3,5),
                             ('b','Mean Jaccard by selection rule',88,5),
                             ('c','Mean Jaccard for run voting',3,70),
                             ('d','Paired AUROC differences',88,70)]:
        s.panel(letter,title,x,y,79,58)
    a=s.ax(25,16,54,38,'exact')
    b=s.ax(110,16,54,38,'rules')
    c=s.ax(25,81,54,38,'screens')
    d=s.ax(110,81,54,38,'discrimination')

    # The starting panel is fixed across seed banks by construction.
    forest(a,(0,42),[0,10,20,30,40],4,tags[:4])
    a.grid(False,axis='x')
    for j,rule in enumerate(rules[:4]):
        pct=100*overall.loc[rule,'exact_match']
        a.barh(j,pct,height=.45,color=B)
        a.text(pct+1,j,f'{pct:.1f}',va='center',fontsize=7.4)
    a.set_xlabel('Identical panels (%)')
    for ax,records,names,x,y in [
        (b,[overall.loc[k] for k in rules],tags,128,11),
        (c,[table.loc[screen,'run'] for screen in p.BR],list(p.BN),43,76)
    ]:
        forest(ax,(-.025,1.025),[0,.25,.5,.75,1],len(names),names)
        ax.grid(False,axis='x')
        s.fig.legend(handles=[p.dot(T,'Across seed banks'),p.dot(O,'Across folds','s')],
                     ncol=2,loc='center',bbox_to_anchor=(x/170,1-y/133),
                     fontsize=7.25,columnspacing=1.1,handlelength=1,handletextpad=.4)
        for i,r in enumerate(records):
            fixed=(names[i]=='Initial panel')
            y=i+.135
            if not fixed:
                ax.plot([r.fold_J,r.seed_J],[y,y],lw=.95,color='#93A9B1',zorder=2)
                ax.plot(r.seed_J,y,'o',ms=5,color=T,markeredgecolor='white',markeredgewidth=.55,zorder=4)
                ax.text(r.seed_J,i-.08,f'{r.seed_J:.3f}',ha='center',va='bottom',fontsize=7.1)
            ax.plot(r.fold_J,y,'s',ms=4.8,color=O,markeredgecolor='white',markeredgewidth=.55,zorder=4)
            ax.text(r.fold_J,i-.08,f'{r.fold_J:.3f}',ha='center',va='bottom',fontsize=7.1)
            if fixed:
                ax.text(.80,i,'Fixed across seeds',va='center',ha='center',fontsize=7.05)
        ax.set_xlabel('Jaccard similarity')
    forest(d,(-.00335,.00335),[-.003,-.0015,0,.0015,.003],4,tags[1:],zero=True)
    d.grid(False,axis='x')
    for i,key in enumerate(rules[1:]):
        r=overall.loc[key]
        interval(d,i,r.run_minus,r.low,r.high,L,'D',4.75)
        d.text(.00032,i-.14,f'{r.run_minus:+.5f}'.replace('-','−'),
               va='bottom',fontsize=7.15)
    d.set_xlabel('Run voting minus comparator (95% CI)')
    axes=[a,b,c,d]
    require_matplotlib_panel_alignment(s.fig,axes=axes,panel_ids=[ax.get_label() for ax in axes],
        row_groups=[['exact','rules'],['screens','discrimination']],
        column_groups=[['exact','screens'],['rules','discrimination']],strict=True,
        json_out=QA/'fig7_axes.json')
    save(s,7,[['a','b'],['c','d']],[['a','c'],['b','d']])

if __name__=='__main__':
    for k in sys.argv[1:] or ['3','4','5','6','7']:
        {'3':f3,'4':f4,'5':f5,'6':f6,'7':f7}[k]()
