"""Render original aggregate results. Run python comparisons.py --press from any directory."""
from pathlib import Path
import sys, os, base64
from importlib.util import find_spec
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib import font_manager
import seaborn as sns

HERE=Path(__file__).resolve().parent
BASE=HERE/'plates'
DATA=HERE/'data'
OUT=BASE
QA=BASE/'qa'
PRE=BASE
for q in (OUT,QA,PRE):q.mkdir(exist_ok=True,parents=True)
WIDTH_MM=170
ink='#192938'
muted='#25394A'
rule='#CBD7DE'
fine='#DFE7EC'
teal='#007A78'
navy='#21527D'
copper='#C45D29'
sand='#F2B477'
pale='#D9E5EC'
yellow='#D6912D'
purple='#795B92'
white='#FFFFFF'
screens=['SVM-L1','XGBoost','Boruta-RF']
centres=['Emory','Mayo','Mount Sinai','Rush']
rules=['Run voting','Most frequent','Distinct panels','Highest score','Initial panel']
keys=['run','mode','unique','best','start']
screens_k=['svm_l1','xgboost','boruta_rf']
sns.set_theme(context='paper',style='ticks',font_scale=1,rc={
    'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'wefs-plates',
    'axes.unicode_minus':True,'axes.linewidth':.55,'axes.edgecolor':muted,
    'font.size':7.5,'axes.labelsize':7.5,'xtick.labelsize':7.1,'ytick.labelsize':7.4,
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':ink,
    'xtick.major.size':2.1,'ytick.major.size':0,'xtick.major.width':.55,
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,
    'lines.solid_capstyle':'round','legend.frameon':False,'figure.facecolor':'white',
    'figure.dpi':144,'savefig.facecolor':'white','axes.facecolor':'white'})
MEDIUM=font_manager.FontProperties(family=['Inter','Arial'],fname=str(HERE/'fonts'/'Inter-Medium.ttf'),weight=500)
BOLD=font_manager.FontProperties(family=['Inter','Arial'],fname=str(HERE/'fonts'/'Inter-Bold.ttf'),weight=700)
for item in (MEDIUM,BOLD):
    font_manager.fontManager.addfont(item.get_file())
def read(name):
    root=DATA/'ga' if name in ('summary','contrasts','exploratory_recovery') else DATA/'ampad/main' if name in ('objective','cross_lock') else DATA
    return pd.read_csv(root/(name+'.csv'),float_precision='round_trip')
def fmt(x,n=3):return f'{x:.{n}f}'.replace('-','−')
def sign(x,n=5):return f'{x:+.{n}f}'.replace('-','−')
def drawline(a,x,y,x1,y1,col=rule,lw=.6,**kw):
    a.plot([x,x1],[y,y1],color=col,lw=lw,**kw)
def symbol(a,x,y,col,marker='o',size=4.6,whiteedge=True,**kw):
    a.plot(x,y,marker=marker,markersize=size,ls='none',color=col,mec=white if whiteedge else col,mew=.55,zorder=6,clip_on=False,**kw)
class Page:
    def __init__(self,num,height):
        self.n=num
        self.h=height
        self.f=plt.figure(figsize=(WIDTH_MM/25.4,height/25.4),layout=None)
        self.frames={}
        self.groups=[]
    def box(self,x,y,w,h,id):
        return self.f.add_axes([x/WIDTH_MM,1-(y+h)/self.h,w/WIDTH_MM,h/self.h],label=id)
    def tx(self,x,y,label,size=7.4,c=ink,ha='left',bold=False,**kw):
        return self.f.text(x/WIDTH_MM,1-y/self.h,label,fontsize=size,va='center',ha=ha,color=c,
                  weight='bold' if bold else ('medium' if 'fontproperties' in kw else 'normal'),**kw)
    def panel(self,id,title,x,y,w,h):
        a=self.box(x,y,w,h,id)
        a.set(xlim=(0,w),ylim=(h,0))
        a.set_axis_off()
        a.patch.set_visible(False)
        a.text(0,2.125 if self.n==3 else 2.35,id,va='center',fontproperties=BOLD,fontweight='bold',fontsize=10.8,color='#0D151C')
        self.tx(x+5.8,y+2.4,title,8.65,fontproperties=MEDIUM)
        self.frames[id]=a
        return a
    def stroke(self,x,y,x1,y1,col=rule,lw=.55):
        self.f.add_artist(mpl.lines.Line2D([x/WIDTH_MM,x1/WIDTH_MM],[1-y/self.h,1-y1/self.h],color=col,lw=lw))
    def key(self,x,y,col,label,m='o',w=4,size=7.3):
        if m=='bar':
            self.f.add_artist(Rectangle(((x-w/2)/WIDTH_MM,1-(y+1)/self.h),w/WIDTH_MM,2/self.h,facecolor=col,lw=0))
        else:
            self.f.add_artist(mpl.lines.Line2D([x/WIDTH_MM],[1-y/self.h],marker=m,ls='none',ms=4.2,mew=0,color=col))
        self.tx(x+(w/2+1.1 if m=='bar' else 2.3),y,label,size)
    def save(self,rows,columns):
        self.f.canvas.draw()
        name='fig'+str(self.n)
        groups=[(list(self.frames.values()),rows,columns,True)]+self.groups
        if find_spec('audit_panel_alignment'):
            from audit_panel_alignment import require_matplotlib_panel_alignment
            for i,(axes,rg,cg,labs) in enumerate(groups):
                names=[a.get_label() for a in axes]
                require_matplotlib_panel_alignment(self.f,axes=axes,panel_ids=names,
                    row_groups=rg,column_groups=cg,strict=True,require_panel_labels=labs,
                    json_out=QA/(name+'_alignment_'+str(i)+'.json'))
        for a in self.f.axes:
            assert 0<=a.get_position().x0<a.get_position().x1<=1
        for obj in self.f.findobj(mpl.text.Text):
            if obj.get_visible() and obj.get_text().strip():
                assert obj.get_fontsize()>=6.99,(obj.get_text(),obj.get_fontsize())
        self.f.savefig(PRE/(name+'.png'),dpi=320)
        self.f.savefig(OUT/(name+'.pdf'),metadata={'CreationDate':None,'Title':f'WrapEvoFS | Figure {self.n}'})
        self.f.savefig(OUT/(name+'.svg'),metadata={'Date':None,'Title':f'WrapEvoFS | Figure {self.n}'})
        svg=OUT/(name+'.svg')
        styles=[]
        for prop,weight in ((MEDIUM,500),(BOLD,700)):
            data=base64.b64encode(Path(prop.get_file()).read_bytes()).decode('ascii')
            styles.append("@font-face{font-family:'Inter';font-weight:"+str(weight)+";src:url(data:font/ttf;base64,"+data+") format('truetype')}")
        svg.write_text(svg.read_text(encoding='utf8').replace('<defs>','<defs><style type="text/css">'+'\n'.join(styles)+'</style>',1),encoding='utf8')
        if '--press' in sys.argv:
            self.f.savefig(OUT/(name+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
        plt.close(self.f)
        print('Saved',name,flush=True)
    def align(self,axes,columns=False):
        labels=[a.get_label() for a in axes]
        self.groups.append((axes,[] if columns else [labels],[labels] if columns else [],False))

def scale(a,n,lo,hi,ticks,lab=None,grid=True,labels=None):
    a.set(xlim=(lo,hi),ylim=(n-.5,-.5))
    a.set_axisbelow(True)
    a.set_xticks(ticks,labels if labels is not None else [f'{v:g}'.replace('-','−') for v in ticks])
    a.set_yticks(range(n),lab if lab is not None else ['']*n)
    a.tick_params(axis='y',pad=3.0,length=0)
    a.tick_params(axis='x',pad=2.2)
    if grid:a.grid(axis='x',lw=.48,color=fine)
    a.spines['bottom'].set_bounds(ticks[0],ticks[-1])
def estimate(ax,y,x,lo,hi,col,shape='D',size=4.5):
    assert ax.get_xlim()[0]<=lo<=x<=hi<=ax.get_xlim()[1]
    ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='none',ecolor=col,elinewidth=1.05,capsize=1.35,capthick=.76,zorder=3)
    symbol(ax,x,y,col,shape,size)
def screen_agreement(s,source):
    s.key(21.0,59.4,teal,'Across seed sets')
    s.key(52.1,59.4,copper,'Across folds','s')
    ax=s.box(24.3,63,56.8,25.3,'screen-agreement')
    scale(ax,3,-.025,1.025,[0,.25,.5,.75,1],screens,False)
    for i,screen in enumerate(screens_k):
        record=source.loc[(screen,'run')]
        y=i+.14
        drawline(ax,record.fold_J,y,record.seed_J,y,'#94ABB9',1.0)
        for value,colour,marker,ms in [(record.fold_J,copper,'s',4.6),(record.seed_J,teal,'o',5.1)]:
            symbol(ax,value,y,colour,marker,ms)
            ax.text(value,y-.135,fmt(value),fontsize=7.15,ha='center',va='bottom',color=ink)
    s.tx(52.7,96.0,'Jaccard similarity',7.4,ink,'center')

def fig3():
    s=Page(3,169)
    dat=read('corrected_summary').set_index(['screen','rule'])
    t=read('tcga_exchange').set_index(['operator','rule'])
    g=read('gse7390_exchange').query("design=='cv'").set_index(['operator','rule'])
    assert len(dat)==20 and len(t)==10 and len(g)==14
    u=dat.loc['all'].copy()
    p=read('priority').query("design=='tcga' and rule=='priority'").iloc[0]
    dp=read('paired').query("design=='tcga' and left=='run' and right=='priority'").iloc[0]
    u.loc['priority',['seed_J','fold_J','run_minus','low','high']]=[p.seed_J,p.fold_J,dp.difference,dp.lower,dp.upper]
    import json
    zero,one,two=json.loads((DATA/'ties.json').read_text())['priority_counts']
    t.loc[('single','priority'),['n0','n1','n2','n3','n4','mean_replacements']]=[zero,one,two,0,0,p['mean']]
    g.loc[('single','priority'),'mean_replacements']=read('priority').query("design=='cv' and rule=='priority'").iloc[0]['mean']
    rlabels=rules[:2]+['Start priority']+rules[2:]
    rkeys=keys[:2]+['priority']+keys[2:]
    a,b,c,d,e,f=[s.panel(k,title,x,y,79,60 if k in "ef" else 46.5) for k,title,x,y in (
        ('a','Feature replacements in TCGA',3,1.5),('b','Agreement by rule in TCGA',88,1.5),
        ('c','TCGA agreement under run voting',3,52.1),('d','Paired AUROC differences in TCGA',88,52.1),
        ('e','TCGA glioma, 6–8 features',3,102.7),('f','TRANSBIG CV, 8 probes',88,102.7))]
    for x,lab,col in zip((26,42,58),('None','One','Two'),(navy,pale,sand)):
        s.key(x,10.0,col,lab,'bar',w=4.4)
    s.tx(76.5,10.0,'Mean',7.3,muted,'center',True)
    aa=s.box(23.7,13.7,46,25.3,'distribution')
    scale(aa,5,0,100,[0,25,50,75,100],rlabels[:-1],False)
    for i,k in enumerate(rkeys[:-1]):
        row=t.loc['single',k]
        assert row.n0+row.n1+row.n2==5700 and row.n3==row.n4==0
        left=0.
        for j,col in enumerate((navy,pale,sand)):
            v=100*row[f'n{j}']/5700
            aa.barh(i,v,height=.68,left=left,color=col,ec='white',lw=.38)
            aa.text(left+v/2,i,fmt(v,1),ha='center',va='center',color=white if j==0 else ink,fontsize=7.15)
            left+=v
        aa.text(114.8,i,fmt(row.mean_replacements),fontsize=7.35,ha='center',va='center',weight='bold' if i==0 else 'normal')
    s.tx(46.7,46.5,'Pairs of final panels (%)',7.4,ink,'center')
    s.key(112,10.0,teal,'Across seed sets')
    s.key(142,10.0,copper,'Across folds','s')
    bb=s.box(109.3,13.7,56.8,25.3,'rule-agreement')
    scale(bb,6,-.025,1.025,[0,.25,.5,.75,1],rlabels,False)
    for j,k in enumerate(rkeys):
        v=u.loc[k]
        if k!='start':
            drawline(bb,v.fold_J,j,v.seed_J,j,'#A3B7C3',1.25)
            symbol(bb,v.seed_J,j,teal,'o',5.1)
            bb.text(v.seed_J+.046,j,fmt(v.seed_J),fontsize=7.1,va='center',color=teal)
        else:
            assert v.seed_J==1
            bb.text(.954,j,'1.000',va='center',ha='right',color=teal,fontsize=7.1)
            bb.plot(1,j,marker='o',ms=4.6,markerfacecolor=white,markeredgecolor=teal,markeredgewidth=1,clip_on=False)
        symbol(bb,v.fold_J,j,copper,'s',4.6)
        bb.text(v.fold_J-.045,j,fmt(v.fold_J),fontsize=7.1,va='center',ha='right',color='#91441F')
    s.tx(137.7,46.5,'Mean Jaccard similarity',7.4,ink,'center')
    screen_agreement(s,dat)
    s.tx(88,59.4,'Comparator',7.4,ink,'left',True)
    s.tx(157.8,59.4,'ΔAUROC',7.4,muted,'center',True)
    dd=s.box(109.3,63,39.8,25.3,'paired')
    scale(dd,5,-.00034,.00034,[-.0003,0,.0003],rlabels[1:],False)
    dd.axvline(0,lw=.75,color='#778894',ls=(0,(2,2)))
    for j,k in enumerate(rkeys[1:]):
        delta=u.loc[k].run_minus
        assert abs(delta)<.0003
        symbol(dd,delta,j,navy,'D',5.3)
        s.tx(157.8,63+(j+.5)*25.3/5,sign(delta),7.35,ink,'center')
    s.tx(129.2,96.0,'Run voting − comparator',7.35,ink,'center')
    # Rainclouds after Allen et al. Each dot is a condition mean across
    # 190 dependent pairs. Only the categorical dimension is jittered.
    import ptitprince as pt
    records=pd.read_csv(DATA/'design'/'conditions.csv')
    pairs=[]
    for x,data,label,n in [(3,t,'tcga',30),(88,g,'cv',10)]:
        ax=s.box(x+20.8,110.2,48.5,44.3,label)
        pairs.append(ax)
        data_part=records.loc[records.design==label]
        groups=[(rule,op) for rule in rkeys[:-1] for op in ('single','double') if (op,rule)!=('double','priority')]
        assert len(data_part)==9*n
        values=[]
        for j,(k,op) in enumerate(groups):
            v=data_part.loc[(data_part.rule==k)&(data_part.operator==op),'mean_replacements'].to_numpy()
            assert len(v)==n and v.min()>=0 and v.max()<3
            np.testing.assert_allclose(v.mean(),data.loc[op,k].mean_replacements,atol=1e-12,rtol=0)
            values.append(v)
        clouds=pd.DataFrame({'value':np.concatenate(values),'row':np.repeat(np.arange(9),n)})
        colours=[teal if op=='single' else '#527FA8' for k,op in groups]
        pt.half_violinplot(data=clouds,x='value',y='row',order=list(range(9)),orient='h',
            color=teal,bw='scott',scale='width',width=.91,offset=0,cut=0,
            gridsize=180,inner=None,linewidth=0,ax=ax)
        assert len(ax.collections)==9
        for j,(body,col,v) in enumerate(zip(list(ax.collections),colours,values)):
            body.set_facecolor(col)
            body.set_alpha(.83)
            np.testing.assert_allclose(body.get_paths()[0].vertices[:,0].min(),min(v))
            np.testing.assert_allclose(body.get_paths()[0].vertices[:,0].max(),max(v))
            # Fixed sequence spreads nearby observations, preserving every x.
            ys=np.empty(n)
            ys[np.argsort(v,kind='stable')]=j+.105+.22*((np.arange(n)*.61803399)%1)
            ax.scatter(v,ys,s=5.2,fc=col,ec='white',lw=.24,alpha=.87,zorder=4)
            symbol(ax,v.mean(),j,ink,'D',4.0)
            s.tx(x+75,110.2+(j+.5)*44.3/9,fmt(v.mean()),7.15,ink,'center')
        ax.set(xlabel='',ylabel='',xlim=(-.10,3.04),ylim=(8.5,-.5))
        ax.set_xticks([0,1,2,3])
        ax.set_yticks([.5,2.5,4,5.5,7.5],rlabels[:-1])
        ax.tick_params(axis='y',pad=2,length=0,labelsize=7.35)
        ax.spines['bottom'].set_bounds(0,3)
        for cut in [1.5,3.5,4.5,6.5]: ax.axhline(cut,color=fine,lw=.48,zorder=0)
    s.tx(85,161.6,'Mean replacements per pair',7.4,ink,'center')
    s.key(50.5,166,teal,'Single exchange')
    s.key(79.5,166,'#527FA8','Double exchange')
    s.key(110.5,166,ink,'Mean','D')
    s.align(pairs)
    s.save([['a','b'],['c','d'],['e','f']],[['a','c','e'],['b','d','f']])

def squaremap(a,arr,lo,hi,colors,discrete=False,size=7.6):
    pal=LinearSegmentedColormap.from_list('sea',colors,256)
    sns.heatmap(arr,cmap=pal,vmin=lo,vmax=hi,ax=a,cbar=False,xticklabels=False,yticklabels=False,
                linewidths=.82,linecolor='white',rasterized=False,annot=False)
    for (r,c),v in np.ndenumerate(arr):
        col=pal((v-lo)/(hi-lo))
        lum=np.dot(np.array(col[:3]),np.array([.299,.587,.114]))
        a.text(c+.5,r+.5,str(int(v)),va='center',ha='center',color=white if lum<.57 else ink,
               fontsize=size,weight='bold' if lum<.57 else 'normal')
def fig7():
    s=Page(7,144.5)
    df=read('objective')
    runs=pd.read_csv(DATA/'ampad/main/run_panels.csv')
    assert len(runs)==60 and runs.SelectedPanel.dtype==bool and runs.Eligible.dtype==bool
    totals=read('cross_lock').set_index(['candidate_bank','locking_rule'])
    assert len(df)==24 and len(totals)==4
    for k in ['updated_feature_count','updated_distinct_masks','updated_lock_score']:
        assert df.groupby(['Center','Branch'])[k].nunique().eq(1).all()
    assert df.original_distinct_masks.eq(5).all()
    data=df.set_index(['Branch','Center','Cap'])
    caps=['Small-cap','Reference-cap']
    a=s.panel('a','Selected features by centre and screen',3,1.5,164,41.5)
    b=s.panel('b','Panel identity across five runs',3,46.1,164,31.7)
    s.key(75,48.5,teal,'Selected panel','bar')
    s.key(105,48.5,'#B6DAD9','Other eligible','bar')
    s.key(134,48.5,'#E4E9F0','Outside tolerance','bar')
    c=s.panel('c','Development AUROC, adaptive minus original',3,80.9,164,28.5)
    d=s.panel('d','Largest gap to the best candidate',3,112.5,164,28.5)
    s.key(116,83.3,copper,'Small cap','o')
    s.key(139.8,83.3,navy,'Reference cap','s')
    s.key(110,114.9,copper,'Top-three medoid','o')
    s.key(139.8,114.9,teal,'Run voting','D')
    heat_clrs=['#F5FAFA','#C2E2E4','#6FB8BE','#318695','#14596F','#133F5C']
    pn=['Small','Reference','Adaptive']
    arrays=[]
    m1=[];m2=[];m3=[]
    for j,br in enumerate(screens):
        x=22+j*49.6
        width=45.6
        for h in [10.2]:
            s.tx(x+22.8,h,br,7.85,ink,'center',fontproperties=MEDIUM)
            s.stroke(x,h+2.42,x+width,h+2.42,'#94ABB9',.62)
        for l,label in enumerate(pn):
            s.tx(x+(l+.5)*width/3,15.6,label,7.3,teal if l==2 else muted,'center',l==2)
        h=s.box(x,18.7,width,23.6,'features'+str(j))
        m1.append(h)
        grid=np.array([[data.loc[br,ctr,cap].original_feature_count for cap in caps]+[data.loc[br,ctr,caps[0]].updated_feature_count] for ctr in centres])
        arrays.append(grid)
        squaremap(h,grid,0,84,heat_clrs,size=7.9)
        # Check the two archival caps for each input and draw the 12 adaptive counts.
        masks=np.array([[data.loc[br,ctr,cap].original_distinct_masks for ctr in centres] for cap in caps]+[
            [data.loc[br,ctr,caps[0]].updated_distinct_masks for ctr in centres]])
        assert (masks[:2,:]==5).all()
        # Anonymous letters restart within each bank. All five positions
        # preserve run order, including copies of the winning panel.
        hm=s.box(x,57.3,width,20.0,'diversity'+str(j));m2.append(hm)
        hm.set(xlim=(0,6.45),ylim=(3.5,-.5))
        hm.axis('off')
        for z in range(5):
            s.tx(x+(z+.5)*width/6.45,54.4,str(z+1),7.2,muted,'center')
        s.tx(x+5.75*width/6.45,54.4,'Distinct',7.05,muted,'center')
        for i,ctr in enumerate(centres):
            panel=runs.loc[(runs.Center==ctr)&(runs.Branch==br)].sort_values('Run')
            assert panel.Run.tolist()==[1,2,3,4,5]
            assert panel.Panel.nunique()==masks[2,i]
            assert panel.loc[panel.SelectedPanel,'Panel'].nunique()==1
            assert panel.Eligible.sum()==data.loc[br,ctr,caps[0]].updated_pool_size
            for z,r in enumerate(panel.itertuples()):
                fill=teal if r.SelectedPanel else ('#B6DAD9' if r.Eligible else '#E4E9F0')
                hm.add_patch(Rectangle((z+.028,i-.418),.944,.836,facecolor=fill,lw=0))
                hm.text(z+.5,i,r.Panel,color=white if r.SelectedPanel else ink,
                        ha='center',va='center',fontsize=7.3)
            hm.text(5.75,i,str(panel.Panel.nunique()),color=ink,ha='center',va='center',fontsize=7.75,weight='bold')
        ax=s.box(x,88.4,width,16.5,'change'+str(j));m3.append(ax)
        scale(ax,4,-.061,.036,[-.05,-.025,0,.025])
        ax.axvline(0,color='#546A7D',ls=(0,(2.4,2.1)),lw=.7)
        for i,ctr in enumerate(centres):
            vv=[data.loc[br,ctr,cap].score_difference for cap in caps]
            assert all(-.061<v<.036 for v in vv)
            drawline(ax,vv[0],i-.152,vv[1],i+.152,'#B1C2CE',.75)
            for v,off,col,mark in zip(vv,[-.152,.152],[copper,navy],['o','s']):
                symbol(ax,v,i+off,col,mark,4.18)
        if j==0:
            for i,ctr in enumerate(centres):
                s.tx(20.3,18.7+(i+.5)*23.6/4,ctr,7.45,ink,'right')
                s.tx(20.3,88.4+(i+.5)*16.5/4,ctr,7.35,ink,'right')
                s.tx(20.3,57.3+(i+.5)*20.0/4,ctr,7.35,ink,'right')
    assert np.max(arrays)==84

    s.align(m1);s.align(m2);s.align(m3)
    for col in zip(m1,m2,m3):
        s.align(list(col[:2]),columns=True)
        s.align(list(col[1:]),columns=True)
    for i,(design,label,n) in enumerate([('original_objective','Original',24),('updated_objective','Adaptive',12)]):
        x=5+85*i
        s.tx(x+37.5,121.0,f'{label} ({n} banks)',7.9,ink,'center',fontproperties=MEDIUM)
        ax=s.box(x+3.5,124.7,68,10.2,'gap'+str(i))
        scale(ax,2,-.0004,.0235,[0,.005,.01,.015,.02],None,False)
        ax.axvspan(0,.01,color='#E2F1EE',lw=0,zorder=0)
        ax.axvline(.01,color=teal,ls=(0,(2,1.7)),lw=.8,zorder=2)
        for j,(k,col,m) in enumerate([('original_top_three',copper,'o'),('regret_constrained',teal,'D')]):
            val=totals.loc[design,k]
            assert val.conditions==n
            v=val.maximum_selected_regret
            if j==0:
                old_gap=v
                drawline(ax,0,j,v,j,col,1.28,zorder=3)
            else:
                drawline(ax,0,j,v,j,col,1.28,zorder=3)
                assert v<=.01<old_gap
            symbol(ax,v,j,col,m,5.0)
            ax.text(v+.00089,j,fmt(v,4),color=ink,fontsize=7.45,va='center',ha='left')
        if not i:both=[ax]
        else:both.append(ax)
    s.align(both)
    s.tx(85,141.6,'Maximum development AUROC gap',7.35,ink,'center')
    s.save([],[['a','b','c','d']])

def fig5():
    s=Page(5,121)
    budgets=['4x3','8x5','16x10','32x20']
    tags=[q.replace('x',' × ') for q in budgets]
    arms=['ga','uniform','no_cross','no_mut']
    names=['Full GA','Uniform search','No crossover','No mutation']
    palette=[teal,copper,'#486996','#875B83']
    marks=['o','s','^','D']
    def load_table(k,idx):
        return read(k).query("branch=='equal_mean'").set_index(idx)
    sm=load_table('summary','method')
    co=load_table('contrasts',['method','reference'])
    rec=load_table('exploratory_recovery','method')
    for i,x in enumerate([27,54,94,131]):
        s.key(x,4.4,palette[i],names[i],marks[i],size=7.65)
    for j,(lab,fld,ylim,tick) in enumerate([
        ('Out-of-fold AUROC','mean_oof_auc',(.823,.8282),[.823,.824,.825,.826,.827,.828]),
        ('Jaccard similarity across folds','across_fold_jaccard',(.346,.393),[.35,.36,.37,.38,.39])]):
        x=3+85*j
        s.panel('ab'[j],lab,x,9.0,79,49.0)
        ax=s.box(x+14.5,17.0,62.8,32.3,fld)
        ax.set(xlim=(-.46,3.46),ylim=ylim)
        ax.set_xticks(range(4),tags)
        ax.set_yticks(tick)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.53,color=fine)
        ax.tick_params(axis='y',pad=3)

        for i,arm in enumerate(arms):
            ys=[sm.at[v+'_'+arm,fld] for v in budgets]
            xx=np.arange(4,dtype=float)
            xx[:3]+=(i-1.5)*.091
            sns.lineplot(x=xx,y=ys,color=palette[i],lw=1.28 if i==0 else .88,
                ls=['-','--','-.',':'][i],estimator=None,errorbar=None,legend=False,ax=ax)
            for u,v in zip(xx[:3],ys[:3]):
                symbol(ax,u,v,palette[i],marks[i],4.85)
        assert sm.loc[[budgets[-1]+'_'+arm for arm in arms],fld].nunique()==1
        symbol(ax,3,ys[3],ink,'o',5.3)
        if j==0:ab=[ax]
        else:ab.append(ax)
    s.align(ab)
    s.tx(85,57.2,'Population size × generations',7.4,ink,'center')
    s.panel('c','Paired AUROC differences',3,62.2,79,56.0)
    s.panel('d','Recovery of the exhaustive choice',88,62.2,79,56.0)
    # Small dots show both repeats of each screen (Lord et al., SuperPlots).
    # Repeated partitions are dependent. No unit is used as an independent trial.
    rep=pd.read_csv(DATA/'design'/'budget.csv').pivot(index=['branch','repeat'],columns='method',values='mean_oof_auc')
    ac=s.box(17.5,76.5,62.8,33.2,'differences')
    ac.set(xlim=(-.46,3.46),ylim=(-.010,.010))
    ac.set_xticks(range(4),tags)
    ac.set_yticks([-.01,-.005,0,.005,.01],['−0.010','−0.005','0','0.005','0.010'])
    ac.set_axisbelow(True)
    ac.grid(axis='y',lw=.52,color=fine)
    ac.axhline(0,color=muted,lw=.65,ls=(0,(2,2)))
    # Match the two SuperPlot layers with the same markers and opacity.
    for j in range(1,4):
        for xx,shape,ms,alpha in [(15+2.35*j,'o',3.0,.48),(49+3.25*j,marks[j],5.25,1)]:
            s.f.add_artist(mpl.lines.Line2D([xx/WIDTH_MM],[1-71.6/s.h],marker=shape,ls='none',ms=ms,mew=0,alpha=alpha,color=palette[j]))
    s.tx(24.2,71.6,'Screen × repeat',7.25,ink)
    s.tx(61.1,71.6,'Mean',7.25,ink)
    for i,b in enumerate(budgets):
        if i:ac.axvline(i-.5,color=fine,lw=.6)
        for j,arm in enumerate(arms[1:],1):
            v=co.loc[(b+'_ga',b+'_'+arm)]
            sample=(rep[b+'_ga']-rep[b+'_'+arm]).to_numpy()
            assert len(sample)==6 and np.abs(sample).max()<.01
            np.testing.assert_allclose(sample.mean(),v.delta_auc,atol=1e-12,rtol=0)
            if i==3:
                assert (sample==0).all()
                continue
            x=i+(j-2)*.289
            dx=np.zeros(6)
            dx[np.argsort(sample)]=[-.093,.093,-.093,.093,-.093,.093]
            ac.scatter(x+dx,sample,s=8.6,facecolor=palette[j],linewidths=0,alpha=.48)
            symbol(ac,x,v.delta_auc,palette[j],marks[j],5.25)
    symbol(ac,3,0,ink,'o',5.25)
    s.tx(48.9,117.8,'Full GA − comparator',7.45,ink,'center')
    vals=np.array([[rec.loc[b+'_'+arm,'final_matches'] for arm in arms] for b in budgets])
    assert all(sm.at[b+'_'+arm,'same_as_exhaustive']==vals[i,j] for i,b in enumerate(budgets) for j,arm in enumerate(arms))
    assert vals[-1].tolist()==[30]*4
    ad=s.box(102.5,76.5,62.8,33.2,'recovery')
    squaremap(ad,vals,0,30,['#F1F6F8','#BEDCE1','#72B6B5','#378B8F','#105168'],size=8.4)
    for i,name in enumerate(['Full GA','Uniform','No cross.','No mut.']):
        s.tx(102.5+(i+.5)*15.7,71.6,name,7.1,muted,'center',True)
        s.tx(100.8,76.5+(i+.5)*8.3,tags[i],7.4,ink,'right')
    s.tx(133.9,117.8,'Matching final panels (out of 30)',7.45,ink,'center')
    s.align([ac,ad])
    s.align([ab[0],ac],True)
    s.align([ab[1],ad],True)
    s.save([['a','b'],['c','d']],[['a','c'],['b','d']])

if __name__=='__main__':
    for num,fn in [(3,fig3),(7,fig7),(5,fig5)]:
        if not any(q.isdigit() for q in sys.argv[1:]) or str(num) in sys.argv[1:]:fn()
