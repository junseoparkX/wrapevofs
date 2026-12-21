"""Figure S36. Run python choice.py from figure_source. No model fits."""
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
 if gate:gate(fig,axes=axes,panel_ids=ids,row_groups=rows,column_groups=[ids],strict=True,json_out=str(P/(n+'.alignment.json')))
 for fmt in ['pdf','svg','png']:
  fig.savefig(O/(n+'.'+fmt),dpi=220,facecolor='white')
 fig.savefig(O/(n+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
 plt.close(fig)

def legend(x,y,t,c,m):
 fig.add_artist(mpl.lines.Line2D([x/170],[1-y/H],color=c,marker=m,ms=4.6,transform=fig.transFigure))
 tx(x+3,y,t)
def draw():
 raw=pd.read_csv(P/'data/single_seed_auroc.csv')
 scores=raw.mean_auroc
 tab=pd.read_csv(P/'data/initial_choice.csv')
 setup(155)
 label(1,4,'a','TRANSBIG voting performance by seed set')
 legend(39,12,'Repeat 1',teal,'o');legend(66,12,'Repeat 2',amber,'^');legend(93,12,'Mean',ink,'s')
 tx(163,12,'Hold  0.878–0.880',align='right',font=medium,color=blue)
 a=ax(39,18,124,39)
 a.set_ylim(.858,.902);a.set_xlim(.3,20.7)
 assert raw[['repeat_1','repeat_2']].min().min()>.858 and raw[['repeat_1','repeat_2']].max().max()<.902
 a.set_yticks([.86,.87,.88,.89,.90],['0.86','0.87','0.88','0.89','0.90'])
 a.set_xticks(np.arange(1,21))
 a.set_ylabel('AUROC',labelpad=6);a.set_xlabel('Seed set in planned order',labelpad=4)
 a.axhspan(.878,.880,fc='#D6E6F3',zorder=0)
 for v in [.878,.880]:a.axhline(v,color=blue,lw=.45,zorder=1)
 for i,row in raw.iterrows():
  a.vlines(i+1,row.repeat_1,row.repeat_2,color='#99B0BF',lw=.85)
  for val,c,m in [(row.repeat_1,teal,'o'),(row.repeat_2,amber,'^'),(row.mean_auroc,ink,'s')]:
   a.plot(i+1,val,marker=m,color=c,ms=4.8,mew=.5,mec='white',zorder=3)
 label(1,72,'b','Choice of procedure for a minimum AUROC of 0.879')
 bb=ax(39,76.5,124,21)
 bb.axis('off')
 for x,title in zip([2,52,82,112,149],['Voting target','Initial','RF-RFE','Voting','Action']):
  tx(x,80,title,7.6,font=bold,align='left' if x==2 else 'center')
 ds=json.loads((P/'data/ties.json').read_text())['policies']
 for i,(action,row) in enumerate(zip(['Refit for validation','Redesign'],[ds[2],ds[8]])):
  y=87.2+7.2*i
  tx(2,y,['Average over 20 sets','Use set 1 only'][i],7.65,font=medium)
  for x,key in zip([52,82,112],['start','rfe','run']):
   tx(x,y,'%.6f'%float(row['AUROC'][key]),7.5,ink,'center')
  tx(149,y,action,7.6,[teal,amber][i],'center',bold)
 label(1,104,'c','Net reduction in replacements when overlap resolves frequency ties')
 legend(39,112,'Initial-panel choice changed',teal,'o');legend(103,112,'Other pairs',blue,'s')
 b=ax(39,117,124,24)
 b.set_ylim(2.5,-.5);b.set_xlim(-32,173)
 b.set_xticks([-25,0,25,50,75,100,125,150])
 b.set_yticks([0,1,2],['TCGA','TRANSBIG CV','Hospital holdouts'])
 b.set_xlabel('Net reduction in replacements across seed-set pairs',labelpad=4)
 b.axvline(0,c=ink,lw=.65)
 for j,row in tab.iterrows():
  for val,pos,c,mark in [(row.changed_net,j-.18,teal,'o'),(row.other_net,j+.18,blue,'s')]:
   b.hlines(pos,min(0,val),max(0,val),linewidth=2.2,color=c)
   b.plot(val,pos,marker=mark,color=c,ms=4.6)
   b.text(val+6 if val>=0 else val-6,pos,str(val).replace('-','−'),color=c,va='center',ha='left' if val>=0 else 'right',fontproperties=medium,fontsize=7.5)
 for axis in [a,b]:
  axis.spines['bottom'].set_visible(True);axis.spines['bottom'].set_color(ink)
  axis.tick_params(bottom=True,length=2.3,width=.48)
 finish('S36',[a,bb,b],['a','b','c'],[])
if __name__=='__main__':draw()
