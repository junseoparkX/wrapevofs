"""Replacement chart layers for the preserved multi-panel vector plates."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import pandas as pd,numpy as np
from matplotlib.lines import Line2D
from redraw import require_matplotlib_panel_alignment
mpl.rcParams.update({'font.family':'Arial','font.size':7.4,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.55,'xtick.labelsize':7.15,'ytick.labelsize':7.15})
T,O,B,ink,hair='#127E7A','#CC772B','#416EA1','#1C3647','#9AB3BE'
P=Path(__file__).resolve().parent
Odir=P/'plates'; Odir.mkdir(exist_ok=True)
def new(h):
 global fig,H
 H=h
 fig=plt.figure(figsize=(170/25.4,h/25.4))
def frame(x,y,w,h,lab):
 a=fig.add_axes([x/170,1-(y+h)/H,w/170,h/H],label=lab)
 a.tick_params(axis='both',pad=2.5,length=0,colors=ink)
 a.spines[:].set_visible(False)
 return a
def text(x,y,t,ha='center',size=7.5,weight='normal'):
 fig.text(x/170,1-y/H,t,ha=ha,va='center',color=ink,fontsize=size,fontweight=weight)
def legend(x,y,items):
 artists=[Line2D([],[],linestyle='none',marker=m,color=c,label=t,ms=4.8) for m,c,t in items]
 fig.legend(handles=artists,ncol=len(items),frameon=False,loc='center',bbox_to_anchor=(x/170,1-y/H),columnspacing=1.3,handletextpad=.4,handlelength=.9,labelcolor=ink,fontsize=7.3)
def save(tag):
 fig.canvas.draw()
 if tag=='17':
  for axes in [fig.axes[:3],fig.axes[3:]]:
   names=[a.get_label() for a in axes]
   require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=names,row_groups=[names],column_groups=[],strict=True,json_out=Odir/(names[0]+'.json'))
 for fmt in ['pdf','svg','png']:
  fig.savefig(Odir/('detail'+tag+'.'+fmt),dpi=350,transparent=True)
 plt.close(fig)
def detail17():
 new(196)
 counts=pd.read_csv(P/'data/cgga_runs.csv').set_index(['method','condition','run_id'])
 stats=pd.read_csv(P/'data/cgga_agreement.csv').set_index(['method','condition'])
 labs=['SVM-L1','XGBoost','Boruta-RF']
 keys=['svm_l1','xgboost','boruta_rf']
 conditions=['no_penalty','penalty']
 text(8.6,54.7,'Selected features by run',ha='left',size=9.1)
 legend(124,54.7,[('s',O,'No guidance'),('o',T,'Size guidance')])
 for j,method in enumerate(keys):
  x=17+j*51
  text(x+20.5,61,labs[j],size=7.8)
  a=frame(x,64,41,21,'counts'+str(j))
  a.set(xlim=(.45,5.55),ylim=(-1,49))
  a.set_xticks(range(1,6))
  a.set_yticks([0,20,40] if j==0 else [])
  a.spines['bottom'].set_visible(True);a.spines['bottom'].set_color(hair)
  for k in range(1,6):
   vals=[counts.loc[method,c,k].n_features for c in conditions]
   assert vals[0]>vals[1]
   a.plot([k-.085,k+.085],vals,lw=1.05,color=hair)
   for t,(v,color,m) in enumerate(zip(vals,[O,T],'so')):
    u=k+(.085 if t else -.085)
    a.plot(u,v,m,color=color,ms=4.45,mew=.45,mec='white')
    a.annotate(str(v),(u,v),xytext=(0,6.2 if not t else -6.2),textcoords='offset points',ha='center',va='center',fontsize=7.1,color=ink)
  for c in conditions:assert abs(counts.loc[(method,c),'n_features'].mean()-stats.loc[method,c].mean_features)<1e-8
 legend(124,153.8,[('s',O,'No guidance'),('o',T,'Size guidance')])
 for j,(metric,lab,lim,ticks) in enumerate([('mean_features','Mean feature count',(0,46),[0,20,40]),('mean_pairwise_jaccard','Mean Jaccard',(.10,.59),[.2,.3,.4,.5]),('nogueira_stability','Nogueira stability',(-.05,.46),[0,.1,.2,.3,.4])]):
  x=20+j*50
  text(x+22,161,lab, size=7.8)
  a=frame(x,165,44,22,'summary'+str(j))
  a.set(xlim=lim,ylim=(2.5,-.5))
  a.set_xticks(ticks)
  a.set_yticks([0,1,2] if not j else [],labs if not j else [])
  a.spines['bottom'].set_visible(True);a.spines['bottom'].set_color(hair)
  a.tick_params(axis='x',length=2,width=.55)
  for i,key in enumerate(keys):
   v=[stats.loc[key,c][metric] for c in conditions]
   a.plot(v,[i-.1,i+.1],color=hair,lw=1.2)
   for t,(val,color,m) in enumerate(zip(v,[O,T],'so')):
    yy=i+(.1 if t else -.1)
    a.plot(val,yy,m,ms=4.7,mec='white',mew=.4,color=color)
    side=-1 if val<max(v) else 1
    a.annotate(format(val,'.3f' if j else '.1f'),(val,yy),xytext=(side*4.7,0),textcoords='offset points',ha='left' if side==1 else 'right',va='center',color=ink,fontsize=7.1)
 save('17')
def detail26():
 new(158)
 df=pd.read_csv(P/'data/stabl_selected.csv').sort_values('max_stability',ascending=False)
 assert len(df)==8 and df.shared.sum()==5
 legend(129,90,[('o',T,'Protein'),('o',O,'Metabolite'),('D',ink,'Shared')])
 a=frame(128,95,37,45,'frequency')
 a.set(xlim=(.79,1.012),ylim=(7.5,-.5))
 a.set_xticks([.8,.9,1.],['0.80','0.90','1.00'])
 a.set_yticks([])
 a.spines['bottom'].set_visible(True);a.spines['bottom'].set_color(hair)
 a.tick_params(axis='x',length=2,width=.55)
 a.set_xlabel('Maximum selection frequency',fontsize=7.35,color=ink)
 for i,r in enumerate(df.itertuples()):
  v=r.max_stability
  c=T if r.omic=='PROT' else O
  text(89,95+45*(i+.5)/8,r.feature.split('__')[1],ha='left',size=7.05)
  a.plot(v,i,'D' if r.shared else 'o',color=c,ms=5.3,mew=.5,mec='white')
  a.annotate(f'{v:.3f}',(v,i),xytext=(-6 if v>.915 else 6,0),textcoords='offset points',ha='right' if v>.915 else 'left',va='center',color=ink,fontsize=7.3)
 save('26')
if __name__=='__main__':detail17();detail26()
