"""Rebuild supplementary panels from the frozen aggregate results."""

# This plate needs only the lightweight plotting dependencies.
import sys
if __name__ == '__main__' and sys.argv[1:] == ['35']:
    from repeatability import supplement_figure
    supplement_figure()
    raise SystemExit(0)
from redraw import *
import ast
WIDTH_MM = 170
mpl.rcParams.update({"font.family":"Arial","font.size":7.5,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none"})
def load(name):return pd.read_csv(DATA/(name+'.csv'),float_precision='round_trip')
def finish(s,num,groups,rows=(),cols=()):
    tag='S'+str(num).zfill(2)
    fig=s.fig
    fig.canvas.draw()
    for it in fig.findobj(Text):
        if it.get_visible() and it.get_text():assert it.get_fontsize()>=6.99
    for i,axes in enumerate([s.frames]+groups):
        labels=[ax.get_label() for ax in axes]
        require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=labels,row_groups=list(rows) if not i else [labels],
              column_groups=list(cols) if not i else [],require_panel_labels=not i,strict=True,json_out=QA/f'{tag}_{i}.json')
    fig.savefig(OUT/(tag+'.pdf'),metadata={'CreationDate':None})
    fig.savefig(OUT/(tag+'.svg'),metadata={'Date':None})
    assert np.isclose(fig.get_figwidth()*25.4,WIDTH_MM)
    fig.savefig(OUT/(tag+'.png'),dpi=350)
    plt.close(fig)
    print(tag,flush=True)
def divide(ax,ys):
    for q in ys:ax.axhline(q,color=gridline,lw=.57,zorder=0)
def point(ax,y,est,lo,hi,col,marker='o',size=4.35):
    ax.plot(est,y,color=col,marker=marker,ms=size+.55,markeredgewidth=.5,markeredgecolor='white',ls='none',zorder=4)
def tile(ax,i,v,vmax=.01,signed=True,n=4,base=0):
    from matplotlib.patches import Rectangle
    scale=np.clip(abs(v-base)/(vmax-base),0,1)
    ax.add_patch(Rectangle((0,i-.483),1,.966,facecolor=T if v>0 or not signed else O,alpha=.045+.43*scale if v else .03,lw=0))
    if abs(v)<1e-12:v=0.
    val=format(float(v),('+' if signed and v else '')+'.'+str(n)+'f').replace('-','−')
    ax.text(.5,i,val,ha='center',va='center',fontsize=7.45,color=ink)
def rows(ax,labs,n):
    ax.set(xlim=(0,1),ylim=(n-.5,-.5),xticks=[])
    ax.set_yticks(range(n) if labs else [],labs)
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=4,labelsize=7.25)
def s02():
    d=p.banks()
    s=p.Sheet(139)
    axes=[]
    for j,(title,key) in enumerate([('Selected features','feature_count'),('Distinct panels','distinct_masks'),('Training AUROC','lock_score')]):
        left=37+j*44.5
        s.panel('abc'[j],title,left,5,41,124)
        a=s.ax(left,17,41,112,key);axes.append(a)
        ar=[]
        for i,br in enumerate(p.BN):
            if not j:s.text(2,17+(2+4*i)*112/12,br,7.4)
            for k,site in enumerate(p.CN):
                if not j:s.text(left-1,17+(4*i+k+.5)*112/12,site,7.3,'right')
                x,y=[d.loc[br,site,c] for c in p.FULL]
                ar.append([x['original_'+key],y['original_'+key],x['updated_'+key]])
        v=np.array(ar,float)
        grid(a,v,np.vectorize(lambda x:format(x,'.3f' if j==2 else '.0f'))(v),[0,1,.77][j],[90,5,.90][j],size=7.45)
        for t,lab in enumerate(['Small','Ref.','Adaptive']):
            s.text(left+(t+.5)*41/3,12.5,lab,7.35,'center')
        for y in (4,8):a.axhline(y,lw=1,color='#7396A3')

    finish(s,2,[axes],[list('abc')])
def s18():
    d=load('benchmark').set_index(['method','variant'])
    b=load('benchmark_difference').set_index(['method','comparator'])
    draws=load('benchmark_boot')
    assert len(draws)==2000
    methods=['rfecv_only','elastic_net','best_cv','full_medoid','unrestricted_medoid','regret_medoid']
    labels=['RFECV-only','Elastic Net','Highest CV','Top-three','Full-bank','Regret']
    s=p.Sheet(158)
    s.panel('a','Held-out AUROC and selected feature count',3,5,164,65)
    s.panel('b','Paired AUROC differences for the regret-constrained medoid',3,78,164,70)
    groups=[[],[]]
    for j,br in enumerate(p.BR):
        x=24+j*49
        a=s.ax(x,17,35.8,46,'level'+str(j));groups[0].append(a)
        rows(a,labels if j==0 else [],6)
        s.text(x+17.9,12,p.BN[j],8,'center')
        s.text(x+40,12,'k',7.5,'center')
        c=s.ax(x,91,35.8,50,'difference'+str(j));groups[1].append(c)
        s.text(x+17.9,86,p.BN[j],8,'center')
        forest(c,(-.30,.30),[-.2,0,.2],5,labels[:-1] if not j else [],True)
        for i,m in enumerate(methods):
            r=d.loc[br,m]
            tile(a,i,r.estimate,.8,False,3,base=.5)
            s.text(x+40,17+46*(i+.5)/6,str(int(r.n_features)),7.35,'center')
            if i==5:continue
            q=b.loc[br,m];v=draws[br+'__'+m].values
            np.testing.assert_allclose(np.quantile(v,[.025,.975]),[q.ci_low,q.ci_high],atol=1e-7)
            if (v==0).all():
                c.plot(0,i,'D',mfc='white',mec=T,ms=4);continue
            assert v.min()>=-.30 and v.max()<=.30
            h,edges=np.histogram(v,np.arange(-.30,.301,.01))
            mid=(edges[:-1]+edges[1:])/2
            assert max(h)<525
            c.bar(mid,-h/650,bottom=i+.31,width=.0101,color='#62B7AC',lw=0)
            c.plot(q.difference,i+.25,marker='D',color=ink,ms=3.6)
    s.text(90,152,'Regret-constrained medoid minus comparator',7.6,'center')
    finish(s,18,groups,cols=[['a','b']])
def s19():
    s=p.Sheet(122)
    d=load('nested_fold')
    b=load('nested_overall').set_index(['rule','metric'])
    assert d.outer_test_n.sum()==214
    axes=[]
    for j,(lab,keys,lim,ticks) in enumerate([('Selected run in each fold',['legacy_selected_run_id','upgraded_selected_run_id'],(-.36,4.36),range(5)),('Outer-fold AUROC',['outer_auroc','new_auroc'],(.54,.82),[.55,.6,.65,.7,.75,.8])]):
        x=3+85*j
        s.panel('ab'[j],lab,x,5,79,48)
        a=s.ax(x+13,12,62,38,'fold'+str(j));axes.append(a)
        forest(a,lim,ticks,5,['F'+str(i) for i in range(1,6)])
        a.set_xlabel(['Run ID','AUROC'][j])
        for i,row in d.iterrows():
            v=[row[q] for q in keys]
            a.plot(v,[i,i],color='#9BB1B8',lw=1.4)
            for h,val in enumerate(v):a.plot(val,i,marker='oD'[h],ms=4.6,color=[O,T][h])
    s.panel('c','Pooled out-of-fold performance across 214 participants',3,66,164,39)
    sub=[]
    for i,(metric,label) in enumerate(zip(['auroc','auprc','balanced_accuracy'],['AUROC','AUPRC','Balanced accuracy'])):
        x=9+i*54
        s.text(x+22,74,label,8,'center')
        a=s.ax(x,79,44,24,metric);sub.append(a)
        forest(a,(.54,.80),[.55,.6,.65,.7,.75,.8],2)
        vals=[b.loc[k,metric].estimate for k in ('original','regret')]
        a.grid(False)
        a.plot(vals,[0,1],lw=1.3,color='#96ADB5')
        for j,k in enumerate(['original','regret']):
            r=b.loc[k,metric]
            point(a,j,r.estimate,r.ci_low,r.ci_high,[O,T][j],'oD'[j],5.2)
            a.annotate(f'{r.estimate:.3f}',(r.estimate,j),xytext=(7,0),textcoords='offset points',va='center',fontsize=7.5,color=ink)
    s.legend(116,[p.dot(O,'Top-three medoid'),p.dot(T,'Regret-constrained medoid','D')])
    finish(s,19,[axes,sub],[['a','b']])
def s27():
    s=p.Sheet(171)
    s.panel('a','Training-derived candidate set',3,5,164,20)
    s.panel('b','Posterior coefficients for the five shared features',3,33,164,48)
    s.panel('c','Held-out discrimination and classification performance',3,89,164,40)
    s.panel('d','Candidates retained under four BLiP settings',3,137,164,31)
    u=load('union_counts').set_index(['from_wrapevfs','from_stabl'])
    ax=s.ax(4,11,162,7,'overlap')
    ax.set(xlim=(0,81),ylim=(0,1));ax.set_axis_off()
    start=0
    for i,pair in enumerate([(1,0),(1,1),(0,1)]):
        n=u.loc[pair,'n']
        ax.barh(.5,n,1,left=start,color=[T,B,O][i],ec='white',lw=.7)
        start+=n
    assert start==81
    s.fig.legend(handles=[Patch(color=c,label=lab) for c,lab in zip([T,B,O],['WrapEvoFS only (73)','Shared (5)','STABL only (3)'])],loc='center',bbox_to_anchor=(.5,1-23/171),fontsize=7.3,ncol=3)
    z=load('shared_posterior').set_index(['feature','contrast'])
    names=['YWHAG','ACHE.1','PPP3CA|PPP3R1','NEFH','S-methylcysteine sulfoxide']
    per=load('bayes_performance')
    groups=[[],[]]
    for j,(k,title,metric,label) in enumerate(zip(['MCI_vs_CN','Dementia_vs_CN','Dementia_vs_MCI'],['MCI vs CN','Dementia vs CN','Dementia vs MCI'],['balanced_accuracy','macro_f1','macro_ovr_auroc'],['Balanced accuracy','Macro F1','Macro AUROC'])):
        x=41+43*j
        aa=s.ax(x,45,37,30,k);groups[0].append(aa)
        s.text(x+18.5,41,title,7.65,'center')
        rows(aa,names if not j else [],5)
        for i,name in enumerate(names):
            r=z.loc[('METAB__' if i==4 else 'PROT__')+name,k]
            tile(aa,i,r.posterior_mean,1,True,3)
        a=s.ax(x,101,37,23,metric);groups[1].append(a)
        forest(a,(.34,.9),[.4,.6,.8],4,['Full Bayes (7,411)','Restricted Bayes (81)','Union RF (81)','STABL RF (8)'] if not j else [])
        s.text(x+18.5,97,label,7.7,'center')
        a.grid(False)
        for i,r in per.iterrows():
            point(a,i,r[metric],None,None,T if i==0 else B)
            a.annotate(f'{r[metric]:.3f}',(r[metric],i),xytext=(-6 if r[metric]>.75 else 6,0),textcoords='offset points',ha='right' if r[metric]>.75 else 'left',va='center',fontsize=7.1)
    blip=load('blip')
    for i,label in enumerate(['Primary','Stricter FDR','Smaller effect','Larger effect']):
        x=4+41.5*i
        ax=s.ax(x,151,37,5,label);ax.set_axis_off();ax.set(xlim=(0,81),ylim=(0,1))
        n=blip.iloc[i].n_selected
        ax.barh(.5,81,1,color='#E4EFF1')
        ax.barh(.5,n,1,color=T)
        s.text(x+18.5,146,label,7.5,'center')
        s.text(x+18.5,161,str(int(n))+' of 81',7.5,'center')
    finish(s,27,groups+[s.fig.axes[-4:]],cols=[list('abcd')])
def s33():
    s=p.Sheet(182)
    folder='screen_sensitivity/'
    points=pd.concat([load(folder+k) for k in ('summary','extended_summary')]).query("screen=='xgboost'").set_index(['cap','method'])
    diff=pd.concat([load(folder+k) for k in ('paired_differences','extended_differences')]).query("screen=='xgboost' and contrast=='GA_vs_Random'").set_index(['cap','method'])
    assert len(diff)==28
    tags=['4x3','8x5','16x10','32x20','32x40','64x20','64x32']
    specs=[('AUROC difference (GA minus random)',(-.0125,.0125),[-.01,0,.01]),('Jaccard difference (GA minus random)',(-.025,.025),[-.02,0,.02]),('Search coverage (%)',(-5,105),[0,50,100]),('Matches to the exhaustive choice (out of 10)',(-.5,10.5),[0,5,10])]
    groups=[]
    for j,(title,lim,ticks) in enumerate(specs):
        y=4+43*j
        s.panel('abcd'[j],title,3,y,164,37)
        axes=[]
        for k,cap in enumerate([50,100,200,500]):
            x=20+38*k
            ax=s.ax(x,y+9,32,25.1,'cap%d_%s'%(cap,j));axes.append(ax)
            s.text(x+16,y+5.5,f'{cap} features',7.3,'center')
            labs=[q.replace('x',' × ') for q in tags] if k==0 else []
            if j<2:rows(ax,labs,7)
            else:forest(ax,lim,ticks,7,labs,False)
            for i,tag in enumerate(tags):
                d=diff.loc[cap,tag+'_ga']
                a,b=[points.loc[cap,tag+'_'+m] for m in ('ga','uniform')]
                np.testing.assert_allclose([d.delta_auc,d.delta_jaccard],[a.auc-b.auc,a.jaccard-b.jaccard],atol=1e-12)
                if j<2:tile(ax,i,[d.delta_auc,d.delta_jaccard][j],[.004,.022][j],True,5)
                else:
                    values=[t.coverage*100 if j==2 else t.same_as_exhaustive for t in (a,b)]
                    assert all(lim[0]<v<lim[1] for v in values)
                    for h,v in enumerate(values):
                        ax.plot(v,i+(h-.5)*.39,marker='os'[h],ms=3.45,color=[T,O][h],mec='white',mew=.34)
        groups.append(axes)
    s.legend(177,[p.dot(T,'GA (c, d)'),p.dot(O,'Random (c, d)','s'),Patch(fc='#8BC6C1',label='Positive (a, b)'),Patch(fc='#E8B98B',label='Negative (a, b)')])
    finish(s,33,groups,cols=[list('abcd')])
def s34():
    s=p.Sheet(156)
    q=load('exchange_distance/summary').query("screen=='equal_mean'").set_index(['cap','method'])
    contrasts=load('exchange_distance/paired').query("screen=='equal_mean' and contrast=='vs_random'").set_index(['cap','method'])
    assert len(contrasts)==12
    specs=[('Out-of-fold AUROC',(.820,.831),[.82,.823,.826,.829]),('Jaccard across training folds',(.24,.45),[.25,.30,.35,.40,.45]),('AUROC difference (GA minus random)',(-.014,.014),[-.01,0,.01]),('Features replaced in final GA panels',(0,30),[0,10,20,30])]
    plots=[]
    for j,(title,lim,ticks) in enumerate(specs):
        x=3+85*(j%2); y=5+73*(j//2)
        s.panel('abcd'[j],title,x,y,79,63)
        ax=s.ax(x+20,y+6,58,54,'plot'+str(j))
        plots.append(ax)
        forest(ax,lim,ticks,16)
        ax.grid(False)
        if j>=2:ax.set(xticks=[],xlim=(0,1));ax.spines[:].set_visible(False)
        if j==2:
            ax.set_xlim(-.0055,.0086)
            ax.set_xticks([-.005,0,.005],['−0.005','0','+0.005'])
            for block in range(4):
                ax.plot([0,0],[4*block+.5,4*block+3.5],lw=.64,color='#617481')
        if j<2:
            for block in range(4):
                for tick in ticks:
                    zero=tick==0
                    ax.plot([tick]*2,[block*4+.5,block*4+3.5],color='#738592' if zero else gridline,lw=.72 if zero else .48,ls='--' if zero else '-',zorder=0)
        for k,(cap,tag) in enumerate([(100,'4x3'),(100,'8x5'),(500,'4x3'),(500,'8x5')]):
            a=4*k
            ax.axhspan(a-.44,a+.44,fc='#EAF1F4',lw=0,zorder=0)
            ax.text(.035,a,f'Cap {cap}      {tag.replace("x"," × ")}',transform=ax.get_yaxis_transform(),va='center',fontsize=7.2,color=ink,fontweight='bold')
            for h,mode in enumerate(['','double_','mixed_']):
                r=a+h+1
                s.text(x+18.5,y+6+(r+.5)*54/16,['Single','Double','Mixed'][h],7.1,'right')
                ga,random=[q.loc[cap,tag+'_'+mode+m] for m in ['ga','uniform']]
                d=contrasts.loc[cap,tag+'_'+mode+'ga']
                np.testing.assert_allclose(d.delta_auc,ga.auc-random.auc,atol=1e-12)
                if j<2:
                    vs=[v.auc if not j else v.jaccard for v in (ga,random)]
                    assert all(lim[0]<v<lim[1] for v in vs)
                    ax.plot(vs,[r-.18,r+.18],lw=.84,color='#98AFB8')
                    for t,v in enumerate(vs):ax.plot(v,r+(t-.5)*.36,marker='os'[t],ms=4,color=[T,O][t],mec='white',mew=.5)
                elif j==2:
                    v=d.delta_auc
                    color=T if v>0 else O
                    ax.plot([0,v],[r,r],color=color,lw=1.05)
                    ax.plot(v,r,'o',ms=4.4,mec='white',mew=.45,color=color)
                    ax.text(.0085,r,f'{v:+.5f}'.replace('-','−'),ha='right',va='center',fontsize=7.15,color=ink)
                else:
                    assert ga.unchanged+ga.one+ga.two==30
                    for t,n in enumerate([ga.unchanged,ga.one,ga.two]):
                        ax.add_patch(mpl.patches.Rectangle((t/3+.002,r-.47),.329,.94,color=['#D7E1E8','#5CBDB0','#345E86'][t],alpha=.13+.78*n/30,lw=0))
                        ax.text((t+.5)/3,r,str(int(n)),color=ink,ha='center',va='center',fontsize=7.25)
    s.legend(72,[p.dot(T,'GA'),p.dot(O,'Uniform random search','s')])
    for t,lab in enumerate(['Unchanged','One','Two']):s.text(108+(t+.5)*58/3,141,lab,7.35,'center')
    s.text(137,150,'Replacements per panel',7.3,'center')
    s.text(45,150,'Difference in AUROC',7.3,'center')
    finish(s,34,[plots[:2],plots[2:]],[list('ab'),list('cd')],[list('ac'),list('bd')])
def s20():
    s=p.Sheet(163)
    s.panel('a','Participant flow and evaluation split',3,5,164,34)
    s.panel('b','Feature count at each stage',3,45,164,48)
    s.panel('c','Agreement across five runs',3,101,79,47)
    s.panel('d','Paired AUROC differences',88,101,79,47)
    # Fixed cohort accounting from the archived VGH analysis.
    flow=[326,262,259,197]
    a=s.ax(4,11,85,19,'flow')
    a.plot(range(4),flow,color='#9CB9C0',lw=1.35)
    a.scatter(range(4),flow,c=[B,B,B,T],s=33,zorder=3,ec='white',lw=.65)
    for j,n in enumerate(flow):a.text(j,n+38,str(n),ha='center',va='center',fontsize=8)
    a.set(ylim=(140,410),yticks=[],xlim=(-.5,3.5))
    a.set_xticks(range(4),['Source','T1ce eligible','Extracted','MGMT linked'])
    a.spines[:].set_visible(False);a.tick_params(length=0)
    ax=s.ax(96,17,69,10,'split')
    ax.barh(0,137,left=0,height=1,color=T)
    ax.barh(0,60,left=137,height=1,color=O)
    ax.set(xlim=(0,197),ylim=(-.5,.5));ax.set_axis_off()
    for pos,n,lab,sub in [(68.5,137,'Development','81 U / 56 M'),(167,60,'Held out','36 U / 24 M')]:
        ax.text(pos,0,str(n),color='white',weight='bold',va='center',ha='center',fontsize=8)
        s.text(96+69*pos/197,13,lab,7.3,'center')
        s.text(96+69*pos/197,31,sub,7.35,'center')
    views=['full_1781','stable_1346']
    count=load('radiomics_compression').set_index(['view','branch','stage'])
    keys=['Direct','RFECV target']+['GA seed '+str(j) for j in range(42,47)]+['Locked']
    ar=np.array([[count.loc[v,br,k].feature_count for k in keys] for v in views for br in p.BR],dtype=int)
    ax=s.ax(35,55,130,35,'counts')
    if np.any(ar <= 0): raise ValueError('All feature counts must be positive')
    grid(ax,np.log(ar),ar,0,np.log(214),size=7.5)
    for i,title in enumerate(['Direct','Target','42','43','44','45','46','Locked']):s.text(35+(i+.5)*130/8,51.6,title,7.3,'center')
    for j,lab in enumerate(['Full','Filtered']):
        s.text(3,55+17.5*(j+.5),lab,7.6)
        for i,br in enumerate(p.BN):s.text(33,55+17.5*j+35*(i+.5)/6,br,7.3,'right')
    st=load('radiomics_stability').set_index(['view','branch'])
    diff=load('radiomics_effects').query("metric=='AUROC'").set_index(['view','branch'])
    axes=[]
    for j,(m,lab,lim,ticks) in enumerate([('mean_pairwise_jaccard_all_five','Jaccard',(-.06,1.05),[0,.5,1]),('nogueira_stability_all_five','Nogueira',(-.055,.09),[-.05,0,.05])]):
        x=21+j*33
        aa=s.ax(x,114,26,32,m);axes.append(aa)
        s.text(x+13,109,lab,7.6,'center')
        forest(aa,lim,ticks,3,p.BN if j==0 else [])
        for i,br in enumerate(p.BR):
            for k,v in enumerate(views):aa.plot(st.loc[v,br][m],i+(k-.5)*.32,marker='os'[k],ms=4.35,color=[T,O][k])
    aa=s.ax(111,114,54,32,'paired')
    ar=np.array([[diff.loc[v,br].delta for br in p.BR] for v in views+['stable_vs_full']])
    grid(aa,ar,np.vectorize(lambda v:'0.000' if abs(v)<1e-12 else f'{v:+.3f}'.replace('-','−'))(ar),-abs(ar).max(),abs(ar).max(),DIVERGE)
    for t,label in enumerate(p.BN):s.text(111+18*(t+.5),109,label,7.25,'center')
    for t,label in enumerate(['Full vs D','Filtered vs D','Filtered vs full']):s.text(110,114+32*(t+.5)/3,label,7.25,'right')

    for x,handles in [(44,[p.dot(T,'Full'),p.dot(O,'Filtered','s')])]:
        s.fig.legend(handles=handles,ncol=len(handles),loc='center',bbox_to_anchor=(x/170,1-158/163),fontsize=7.15,columnspacing=1,handlelength=1,handletextpad=.45)
    finish(s,20,[axes],[['c','d']])
metrics=['auroc','auprc','balanced_accuracy']
mlabs=['AUROC','AUPRC','Balanced accuracy']
def s21():
    s=p.Sheet(142)
    s.panel('a','Nested development AUROC',3,5,79,56)
    s.panel('b','Held-out performance',88,5,79,56)
    s.panel('c','Random-forest importance in the primary SVM-L1 signature',3,70,164,68)
    a=s.ax(22,13,55,42,'nested');b=s.ax(109,13,55,42,'heldout')
    forest(a,(.69,.98),[.7,.8,.9],3,p.BN)
    forest(b,(.46,.84),[.5,.6,.7,.8],3,p.BN)
    a.grid(False)
    nested=load('nested_cv_auroc').set_index('method')
    test=load('heldout_intervals').set_index(['method','metric'])
    for i,br in enumerate(p.BR):
        r=nested.loc[br]
        assert a.get_xlim()[0]<r.estimate-r.sd<r.estimate+r.sd<a.get_xlim()[1]
        a.barh(i,2*r.sd,height=.38,left=r.estimate-r.sd,color='#95D0CA' if not i else '#DEE6EB')
        a.plot(r.estimate,i,'D',color=ink,ms=4)
        a.text(r.estimate,i-.32,f'{r.estimate:.3f}',ha='center',va='center',fontsize=7.35)
        for j,m in enumerate(metrics):
            v=test.loc[br,m]
            point(b,i+(j-1)*.235,v.estimate,v.ci_low,v.ci_high,[T,O,B][j],'osD'[j],4.2)
    a.set_xlabel('Mean AUROC ± 1 SD')
    s.fig.legend(handles=[p.dot(c,l,m) for c,l,m in zip([T,O,B],['AUROC','AUPRC','Bal. acc.'],'osD')],loc='center',bbox_to_anchor=(132/170,1-65/142),ncol=3,handlelength=1,columnspacing=1,handletextpad=.4,fontsize=7.15)
    d=load('primary_feature_importance').sort_values('importance',ascending=False)
    assert len(d)==12
    c=s.ax(30,76,134,54,'importance')
    forest(c,(0,.17),[0,.03,.06,.09,.12,.15],12,d.feature.to_list())
    c.grid(False)
    for i,v in enumerate(d.importance):
        c.plot([0,v],[i,i],color='#B2CDD3',lw=1.25)
        c.plot(v,i,'o',ms=5,color=T if not i else B)
        c.text(v+.003,i,f'{v:.4f}',color=ink,va='center',fontsize=7.15)
    c.set_xlabel('Feature importance')
    finish(s,21,[[a,b]],[['a','b']])
def s23():
    s=p.Sheet(153)
    for i,(lab,y) in enumerate(zip(['Held-out AUROC for size-matched random subsets','Held-out performance at matched size','Top-three medoid minus Elastic Net'],[5,68,111])):
        s.panel('abc'[i],lab,3,y,164,[55,35,34][i])
    score=load('null_model_scores').set_index(['method','comparator'])
    prob=load('null_probs').set_index(['method','comparator'])
    dif=load('null_contrasts').set_index(['method','metric'])
    nulls=load('null_samples')
    groups=[[],[],[]]
    for i,br in enumerate(p.BR):
        x=12+i*53
        a=s.ax(x,15,44,31,'null'+str(i));groups[0].append(a)
        vals=nulls.loc[nulls.method==br,'auroc'].to_numpy()
        assert len(vals)==1000
        xs=np.unique(np.r_[.25,vals,.85])
        ys=(1+np.sum(vals[:,None]>=xs[None,:],axis=0))/1001
        a.fill_between(xs,ys,step='pre',color='#D7EBE8');a.step(xs,ys,where='pre',color=T,lw=.85)
        assert vals.min()>=.25 and vals.max()<=.85
        a.set(xlim=(.25,.85),ylim=(-.04,1.04),xticks=[.3,.4,.5,.6,.7,.8],yticks=[0,.5,1])
        if i==0:a.set_ylabel('Tail probability')
        probs=[]
        for j,m in enumerate(['wrap_locked','elastic_net']):
            v0=score.loc[br,m].auroc; pr=prob.loc[br,m].tail_p
            assert abs((1+np.sum(vals>=v0))/1001-pr)<1e-10
            a.plot(v0,pr,marker='os'[j],ms=4.4,mfc=[T,'white'][j],mec=[T,O][j])
            probs.append(f'{pr:.3f}')
        s.text(x+22,11,p.BN[i]+'   (k = '+str(int(score.loc[br,'wrap_locked'].n_features))+')',7.6,'center')
        s.text(x+22,55,'p = '+' / '.join(probs),7.35,'center')
        for k,(top,lim,ticks) in enumerate([(79,(.55,.75),[.55,.6,.65,.7,.75]),(122,(-.235,.235),[-.2,-.1,0,.1,.2])]):
            m=metrics[i]
            xx=21+i*50
            aa=s.ax(xx,top,43,22,str(k)+br);groups[k+1].append(aa)
            if k:
                forest(aa,(-.11,.11),[-.1,0,.1],3,p.BN if not i else [],True)
                aa.grid(False)
            else:forest(aa,lim,ticks,3,p.BN if not i else [],False)
            s.text(xx+21.5,top-4,mlabs[i],7.55,'center')
            for j,method in enumerate(p.BR):
                row=dif.loc[method,m]
                vals2=[score.loc[method,variant][m] for variant in ('wrap_locked','elastic_net')]
                np.testing.assert_allclose(vals2[0]-vals2[1],row.difference,atol=1e-12)
                if not k:
                    aa.plot(vals2,[j,j],lw=1.4,color='#A7BDC5')
                    for h,val in enumerate(vals2):aa.plot(val,j,marker='os'[h],ms=4.6,mfc=[T,'white'][h],mec=[T,O][h])
                else:
                    v=row.difference
                    cl=T if v>0 else O
                    aa.plot([0,v],[j,j],lw=1.3,color=cl)
                    aa.plot(v,j,'o',ms=4.8,mec='white',mew=.5,color=cl)
                    aa.text(-.012 if v>0 else .012,j,f'{v:+.4f}'.replace('-','−'),ha='right' if v>0 else 'left',va='center',fontsize=7.45,color=ink)
    s.legend(61,[p.dot(T,'Top-three medoid'),p.dot(O,'Elastic Net','s',False)])
    finish(s,23,groups,cols=[list('abc')])

def s10():
    s=p.Sheet(103)
    s.panel('a','Held-out performance',2,5,77,93)
    s.panel('b','Top-three medoid minus Direct',84,5,84,93)
    data=load('adni_absolute').set_index(['metric','branch','variant'])
    diff=load('adni_paired').set_index(['metric','branch'])
    draws=load('adni_paired_draws')
    assert len(draws)==5000
    s.fig.legend(handles=[p.dot(O,'Direct','s'),p.dot(T,'Top-three medoid')],loc='center',bbox_to_anchor=(48/170,1-12/103),ncol=2,fontsize=7.4,handlelength=1)
    s.text(114,12,'Paired bootstrap',7.45,'center')
    s.text(155,12,'Difference',7.45,'center')
    groups=[]
    for i,(key,label) in enumerate(zip(['balanced_accuracy','f1_macro','auroc_macro'],['Balanced accuracy','Macro F1','Macro AUROC'])):
        y=21+i*26
        s.fig.add_artist(mpl.patches.Rectangle((.01,1-(y-1)/103),.98,5/103,transform=s.fig.transFigure,lw=0,fc='#E7F0F3',zorder=-1))
        s.text(3,y-3.5,label,7.75)
        a=s.ax(23,y,52,18,'level'+str(i))
        b=s.ax(88,y,52,18,'paired'+str(i))
        groups.append([a,b])
        forest(a,(.36,.90),[.4,.5,.6,.7,.8,.9],3,p.BN)
        forest(b,(-.20,.2),[-.15,-.075,0,.075,.15],3,[],True)
        for ax in (a,b):
            if i<2:ax.tick_params(labelbottom=False,length=0);ax.spines['bottom'].set_visible(False)
        for j,br in enumerate(p.BR):
            x,z=[data.loc[key,br,k].point for k in ['direct','medoid']]
            a.plot([x,z],[j-.17,j+.17],color='#91A6B0',lw=1.25)
            a.plot(x,j-.17,'s',color=O,ms=4.55,mec='white',mew=.45)
            a.plot(z,j+.17,'o',color=T,ms=4.85,mec='white',mew=.45)
            v=diff.loc[key,br].point
            np.testing.assert_allclose(z-x,v,atol=1e-12)
            u=draws[br+'__'+key].values
            xg=np.linspace(-.2,.2,241)
            h=np.std(u)*len(u)**(-.2)
            den=np.exp(-.5*((xg[:,None]-u[None,:])/h)**2).mean(axis=1)
            b.fill_between(xg,j+.31,j+.31-.73*den/den.max(),color=T,alpha=.76,lw=0)
            b.plot(v,j+.13,'D',ms=3.7,mec='white',mew=.55,color=ink)
            s.text(155,y+6*j+3,f'{v:+.4f}'.replace('-','−'),7.65,'center')
    finish(s,10,groups,[list('ab')])
def s13():
    # Cross-check the plotted contrasts against the distributed interval table.
    intervals = pd.read_csv(V / 'Supplementary_intervals.csv', encoding='utf-8-sig')
    reference = intervals.loc[intervals['Figure'] == 'S13'].set_index('Comparison')['Estimate']
    assert reference.index.is_unique and len(reference) == 27
    source=load('run_secondary').set_index(['branch','budget','right_variant','metric'])
    z=np.array([[source.loc[br,budget,against,key].observed_delta for br in p.BR for budget,against in [('low','direct'),('low','rfecv_only'),('reference','rfecv_only')]] for key in ['macro_auroc','balanced_accuracy','macro_f1']])
    keys = [' | '.join((br, budget, against, metric))
            for metric in ('macro_auroc', 'balanced_accuracy', 'macro_f1')
            for br in p.BR
            for budget, against in [('low', 'direct'), ('low', 'rfecv_only'), ('reference', 'rfecv_only')]]
    np.testing.assert_allclose(z.ravel(), reference.loc[keys].values, rtol=0, atol=1e-12)
    a=z
    s=p.Sheet(124);axes=[]
    for j,label in enumerate(['Macro AUROC','Balanced accuracy','Macro F1']):
        x=45+41*j
        s.panel('abc'[j],label,x,6,39,99)
        ax=s.ax(x,14,39,90,'diff'+str(j));axes.append(ax)
        rows(ax,[],9)
        for i,v in enumerate(a[j]):tile(ax,i,v,.075)
    for i,br in enumerate(p.BN):
        s.text(3,29+30*i,br,7.8)
        for j,lab in enumerate(['Direct','RFECV small','RFECV ref.']):s.text(43,19+30*i+10*j,lab,7.5,'right')
        s.fig.add_artist(mpl.patches.Rectangle((.005,1-(43.6+30*i)/124),.004,29.2/124,transform=s.fig.transFigure,lw=0,fc=[B,L,T][i]))
    s.text(104,109,'Adaptive minus comparator',7.65,'center')
    s.legend(117,[Patch(fc='#A1D0CC',label='Higher with adaptive selection'),Patch(fc='#E7BC93',label='Lower with adaptive selection')])
    finish(s,13,[axes],[list('abc')])

if __name__=='__main__':
    for n in sys.argv[1:] or ['02','10','13','18','19','20','21','23','27','33','34']:
        globals()['s'+n]()
