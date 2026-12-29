"""Regenerate ADNI supplementary figures from the four archived aggregate CSVs.

S10. Compare the same nine method pairs in a shared-row forest display.
The inferential comparison is the paired interval. Marginal CIs are context.
S12. How many selected features recur across screens? Separate composition,
pairwise similarity, and exclusive intersections. Preserve all seven sets.
Python, 170 mm, editable SVG and PDF. Labels at least 7 pt. No new fits.
"""
import os,sys,json
from pathlib import Path
P=Path(__file__).resolve().parent
O=P/'plates';O.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(P/'mpl')
import matplotlib as mpl
mpl.use('Agg')
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from upsetplot import query
auditing=__name__=='__main__' and len(sys.argv)>1
if auditing:sys.path.insert(0,sys.argv[1])
try:from audit_panel_alignment import require_matplotlib_panel_alignment as gate
except ImportError:
 if auditing:raise
 gate=None
sns.set_theme(style='white',context='paper')
mpl.rcParams.update({'font.family':'Arial','svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'text.color':'#142539','axes.unicode_minus':True,'axes.linewidth':.52,'axes.labelcolor':'#142539','xtick.color':'#142539','ytick.color':'#142539','font.size':7.5})
medium=FontProperties(fname=P/'fonts/Inter-Medium.ttf')
bold=FontProperties(fname=P/'fonts/Inter-Bold.ttf')
ink='#142539';teal='#007873';amber='#B5521C';blue='#375E92';hair='#CDD9E1'
br=['svm_l1','xgboost','boruta_rf'];B=['SVM-L1','XGBoost','Boruta-RF']
def data(n):return pd.read_csv(P/'data'/('adni_'+n+'.csv'))
def setup(h):
 global fig,H
 H=h;fig=plt.figure(figsize=(170/25.4,h/25.4),dpi=150,facecolor='white')
def tx(x,y,t,size=7.5,color=ink,align='left',font=None):
 return fig.text(x/170,1-y/H,t,va='center',ha=align,color=color,fontproperties=font,fontsize=size)
def label(x,y,k,t):
 tx(x,y,k,11,font=bold);tx(x+7,y,t,9.1,font=medium)
def ax(x,y,w,h):
 a=fig.add_axes([x/170,1-(y+h)/H,w/170,h/H])
 a.tick_params(left=False,bottom=False,labelsize=7.2,pad=3)
 for sp in a.spines.values():sp.set_visible(False)
 return a
def finish(n,axes,ids,rows):
 fig.canvas.draw()
 if gate:gate(fig,axes=axes,panel_ids=ids,row_groups=rows,column_groups=[],strict=True,json_out=str(P/(n+'.alignment.json')))
 for fmt in ['pdf','svg','png']:
  fig.savefig(O/(n+'.'+fmt),dpi=220,facecolor='white')
 fig.savefig(O/(n+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
 plt.close(fig)
def s10():
 E=data('absolute').set_index(['branch','variant','metric'])
 D=data('paired').set_index(['branch','metric'])
 setup(103)
 label(1,4,'a','Held-out performance');label(83.5,4,'b','Top-three medoid minus Direct')
 for x,t,c,m in [(23,'Direct',amber,'s'),(43,'Top-three medoid',teal,'o')]:
  fig.add_artist(mpl.lines.Line2D([x/170],[1-11.8/H],color=c,marker=m,ms=4.4,transform=fig.transFigure))
  tx(x+2.7,11.8,t,7.6)
 tx(150.2,11.8,'Difference (95% CI)',7.25,align='center',font=medium)
 h=77;y0=16
 a=ax(22,y0,46,h);b=ax(83.5,y0,46,h)
 for axis,lim,xt,labs in [(a,(.385,.915),[.4,.5,.6,.7,.8,.9],['0.4','0.5','0.6','0.7','0.8','0.9']),(b,(-.175,.175),[-.15,-.075,0,.075,.15],['−0.15','−0.075','0','0.075','0.15'])]:
  axis.set(ylim=(11.65,-.35),xlim=lim,yticks=[])
  axis.set_xticks(xt,labs)
  for i in xt:
   for g in (0,4,8):axis.plot([i,i],[g+.43,g+3.54],lw=.73 if i==0 else .34,color='#607586' if i==0 else '#DCE6EB',zorder=0,ls=(0,(3,2)) if i==0 else '-')
  axis.spines['bottom'].set_visible(True);axis.spines['bottom'].set_color('#728495');axis.tick_params(bottom=True,length=2.5,width=.54)
 for i,(m,label_) in enumerate(zip(['balanced_accuracy','f1_macro','auroc_macro'],['Balanced accuracy','Macro F1','Macro AUROC'])):
  y=lambda v:y0+(v+.35)*h/12
  yy=y(i*4)
  fig.add_artist(Rectangle((.004,1-(yy+2.6)/H),.992,5.2/H,transform=fig.transFigure,color='#EAF1F5',linewidth=0,zorder=1.2))
  tx(1.7,yy,label_,7.7,font=medium)
  for j,k in enumerate(br):
   v=i*4+j+1
   tx(1.7,y(v),B[j],7.55)
   for name,offset,c,sym in [('direct',-.185,amber,'s'),('medoid',.185,teal,'o')]:
    r=E.loc[k,name,m]
    a.plot([r.lo,r.hi],[v+offset]*2,c=c,lw=1,solid_capstyle='butt')
    a.plot(r.point,v+offset,marker=sym,mec='white',mew=.52,ms=4.35,color=c)
   r=D.loc[k,m]
   assert abs(E.loc[(k,'medoid',m),'point']-E.loc[(k,'direct',m),'point']-r.point)<1e-10 and r.lo<0<r.hi
   b.plot([r.lo,r.hi],[v]*2,c=blue,lw=1.2,solid_capstyle='butt')
   b.plot(r.point,v,'D',ms=4.5,color=blue,mec='white',mew=.48)
   val=lambda t:f'{t:+.3f}'.replace('-','−')
   tx(139.5,y(v),val(r.point),7.25,align='right')
   tx(141.1,y(v),f'({val(r.lo)}, {val(r.hi)})',7.25)
 finish('S10',[a,b],['a','b'],[['a','b']])
def s12():
 T=data('omics').set_index(['branch','variant','modality'])['count']
 G=data('intersections')
 raw=G.set_index(br)['count'];raw.index=pd.MultiIndex.from_tuples([tuple(map(bool,i)) for i in raw.index],names=B)
 U=query(raw,sort_by='input',sort_categories_by='input',subset_size='sum').subset_sizes.sort_values(ascending=False,kind='stable')
 assert U.tolist()==[27,23,20,5,2,1,0] and len(U)==7
 setup(128)
 label(1,4,'a','Signature composition');label(88,4,'b','Overlap between medoid panels')
 a=ax(24,17,56,36);b=ax(111,17,56,36)
 vals=np.array([[T.get((k,v,m),0) for v in ['direct','medoid'] for m in ['PROT','METAB']] for k in br])
 vals=np.array([[*x[:2],sum(x[:2]),*x[2:],sum(x[2:])] for x in vals])
 for i in range(3):
  tx(1.5,23+12*i,B[i],7.55);tx(88,23+12*i,B[i],7.55)
  tx(111+(i+.5)*56/3,13.8,B[i],7.25,align='center')
 for i,name in enumerate(['Direct','Top-three medoid']):
  tx(38+28*i,9.8,name,7.6,align='center',font=medium)
  for j,n in enumerate(['Prot.','Met.','Total']):tx(24+(3*i+j+.5)*56/6,14.2,n,7.1,align='center')
 for axis in [a,b]:axis.set(xticks=[],yticks=[],ylim=(3,0))
 a.set_xlim(0,6)
 for i,row in enumerate(vals):
  for j,v in enumerate(row):
   bg=(['#FCF4ED','#FCF4ED','#F4DAC4','#EAF5F4','#EAF5F4','#C3E7E3'][j])
   a.add_patch(Rectangle((j,i),1,1,fc=bg,ec='white',lw=1.5))
   a.text(j+.5,i+.5,str(v),ha='center',va='center',fontsize=7.9,fontproperties=medium if j%3==2 else None)
 a.axvline(3,color='white',lw=3)
 sizes=(G[br].values.T@G['count'].values)
 assert np.all(sizes==vals[:,-1])
 b.set_xlim(0,3)
 for i,bi in enumerate(br):
  for j,bj in enumerate(br):
   both=G.loc[(G[bi]==1)&(G[bj]==1),'count'].sum()
   jac=both/(sizes[i]+sizes[j]-both)
   if i==j:lab=f'n = {sizes[i]}';bg='#F0F3F6'
   elif i>j:lab=f'{jac:.3f}';bg=sns.light_palette(teal,as_cmap=True)(.15+jac*4)
   else:lab=str(both);bg=sns.light_palette(amber,as_cmap=True)(.12+.075*both)
   b.add_patch(Rectangle((j,i),1,1,fc=bg,ec='white',lw=1.6))
   b.text(j+.5,i+.5,lab,ha='center',va='center',fontsize=7.8)
 tx(136.8,58,'Shared count',7.25,color=amber,align='right',font=medium)
 tx(141.5,58,'Jaccard',7.25,color=teal,font=medium)
 label(1,65,'c','Features unique to each combination of screens')
 c=ax(24,70,143,54)
 c.set(xlim=(-.5,6.5),ylim=(-20,32),xticks=[],yticks=[])
 for k in [10,20]:
  c.axhline(k,color='#DAE4EB',lw=.44,zorder=0)
 for k in [0,10,20,30]:c.text(-.6,k,str(k),va='center',ha='right',fontsize=7)
 c.axhline(0,lw=.6,c='#8EA1AF')
 for r,yy in enumerate([-5,-11,-17]):
  if r!=1:c.axhspan(yy-2.8,yy+2.8,color='#F2F6F8',lw=0)
  c.text(-.6,yy,B[r],ha='right',va='center',fontsize=7.55)
 for j,(mask,n) in enumerate(U.items()):
  yy=[-5,-11,-17];active=[v for k,v in enumerate(yy) if mask[k]]
  co=teal if len(active)==1 else amber
  c.bar(j,n,.58,color=co,linewidth=0)
  c.text(j,n+1.95,str(n),va='center',ha='center',fontproperties=medium,fontsize=8.15)
  c.scatter([j]*3,yy,s=14,c='#CBD6DF',linewidths=0,zorder=2)
  if len(active)>1:c.plot([j,j],[min(active),max(active)],c=co,lw=1.35,zorder=2.5)
  c.scatter([j]*len(active),active,s=28,fc=co,edgecolors=co,linewidths=.4,zorder=3)
 finish('S12',[a,b,c],['a','b','c'],[['a','b']])
if __name__=='__main__':s10();s12()
