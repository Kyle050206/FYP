"""PNG figures computed directly from development score tables for PyCharm."""
import io
import numpy as np
from .common import check, get, out, write, XCOL

NAVY='#17364C'
GRAY='#546772'
BLUE='#365C91'
JADE='#21776E'
GOLD='#92612B'
BERRY='#A05B8B'
RULE='#DDE5E8'
NAMES=dict(zip(XCOL,['State','Residence','Sex','Age','Ethnic group','Marital status',
                     'Education','Occupation','Industry']))
FAMILIES=['Linear','CatBoost','XGBoost','LightGBM']

def model_name(arm):
    f,scale,loss=arm.split('_')
    return f+'   ·   '+('log wage' if scale=='log' else 'raw wage')+'   ·   '+('absolute loss' if loss=='L1' else 'squared loss')

def create(width,height,title,subtitle):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(width,height),dpi=120,facecolor='white')
    FigureCanvasAgg(fig)
    fig.text(.026,1-.13/height,title,fontsize=15.5,fontweight='bold',color=NAVY,va='top')
    fig.text(.027,1-.46/height,subtitle,fontsize=9.6,color=GRAY,va='top')
    return fig

def style(ax,grid='x'):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.grid(axis=grid,color=RULE,linewidth=.7)
    ax.tick_params(axis='both',length=0,pad=5,labelsize=9.6,colors=NAVY)
    ax.xaxis.label.set_color(GRAY)
    ax.yaxis.label.set_color(GRAY)

def image(fig,name):
    from PIL import Image
    fig.canvas.draw()
    xlim,ylim=fig.canvas.get_width_height()
    check(xlim>650 and ylim>290,'Figure dimensions')
    for ax in fig.axes:
        # Locators include hidden ticks beyond the current view limits.
        labels=list(ax.texts)
        for axis in (ax.xaxis,ax.yaxis):
            lo,hi=sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                if lo<=tick.get_loc()<=hi:labels.extend([tick.label1,tick.label2])
        for txt in labels:
            if not txt.get_visible() or not txt.get_text():continue
            rect=txt.get_window_extent()
            check(rect.x0>=-1 and rect.x1<=xlim+1 and rect.y0>=-1 and rect.y1<=ylim+1,
                  f'Label outside {name}: {txt.get_text()}')
    buffer=io.BytesIO()
    fig.savefig(buffer,format='png',dpi=240,facecolor='white',bbox_inches='tight',pad_inches=.10)
    data=buffer.getvalue()
    with Image.open(io.BytesIO(data)) as im:im.verify()
    write(out(9)/(name+'.png'),data)
    fig.clear()
    return name

def range_plot(ax,block,key,heading,color,decimals=1):
    y=np.arange(4)
    avg=block[block.fold==0].set_index('family').loc[FAMILIES,key].to_numpy()
    folds=block[block.fold!=0].groupby('family')[key]
    lo=folds.min().reindex(FAMILIES).to_numpy()
    hi=folds.max().reindex(FAMILIES).to_numpy()
    lower=min(lo.min(),avg.min(),0)
    upper=max(hi.max(),avg.max(),0)
    w=max(upper-lower,1)
    ax.set_xlim(lower-.10*w,upper+.37*w)
    ax.set_ylim(3.52,-.55)
    style(ax)
    ax.axvline(0,linewidth=1,color='#88999F',linestyle='--')
    ax.hlines(y,lo,hi,lw=3,color=color,alpha=.32)
    ax.scatter(avg,y,s=47,color=color,zorder=4)
    for i,val in enumerate(avg):
        ax.text(upper+.345*w,i,f'{val:+,.{decimals}f}',ha='right',va='center',color=color,fontsize=9.4)
    ax.set_yticks(y)
    ax.set_title(heading,fontsize=11,loc='left',color=NAVY,weight='bold',pad=8)
    ax.locator_params(axis='x',nbins=4)

def log_gain():
    block=get(7,'scale_loss_contrasts')
    fig=create(9.4,3.95,'How much does taking logs reduce absolute error?',
               'Raw MAE minus log MAE in RM. Dots show pooled results. Lines span the five outer folds.')
    axes=fig.subplots(1,2)
    fig.subplots_adjust(left=.153,right=.973,top=.70,bottom=.14,wspace=.16)
    range_plot(axes[0],block,'gain_L2_rm','Squared loss',BLUE)
    range_plot(axes[1],block,'gain_L1_rm','Absolute loss',JADE)
    axes[0].set_yticklabels(FAMILIES)
    axes[1].set_yticklabels([])
    return image(fig,'scale_by_loss')

def correction():
    import matplotlib.lines as ml
    s=get(8,'pooled_sensitivity')
    s=s[s.analysis.eq('cross_fit_log_L2')]
    fig=create(9.4,4.45,'Retransformation and the size of individual errors',
               'Each correction uses training-fold predictions. The log absolute-loss fit provides a separate comparison.')
    ax=fig.subplots(1,2)
    fig.subplots_adjust(left=.15,right=.966,top=.665,bottom=.13,wspace=.19)
    colors=[GRAY,BLUE,JADE,BERRY]
    keys=['direct','global','conditional','log_L1_direct']
    labels=['Direct exponential','Global Duan','Conditional','Log absolute loss']
    markers=['o','s','^','D']
    for i,k in enumerate(('mae_rm','bias_rm')):
        a=ax[i]
        style(a)
        for j,name in enumerate(keys):
            values=s[s.variant.eq(name)].set_index('reference').loc[[f+'_log_L2' for f in FAMILIES],k].to_numpy()
            a.scatter(values,np.arange(4)+(j-1.5)*.145,marker=markers[j],s=39,c=colors[j],zorder=4)
        if i:a.axvline(0,ls='--',color=GRAY,linewidth=1)
        a.set_title(['Mean absolute error (RM)','Mean prediction minus wage (RM)'][i],loc='left',weight='bold',color=NAVY,fontsize=10.6,pad=8)
        a.set_ylim(3.5,-.5)
        a.set_yticks(np.arange(4),FAMILIES if not i else ['']*4)
        a.locator_params(axis='x',nbins=5)
        a.margins(x=.11)
    handles=[ml.Line2D([],[],marker=markers[i],color=colors[i],ls='',label=v) for i,v in enumerate(labels)]
    fig.legend(handles=handles,ncol=4,loc='upper left',bbox_to_anchor=(.017,.842),frameon=False,fontsize=9.3,handletextpad=.25,columnspacing=1.45)
    return image(fig,'correction_tradeoff')

def deciles(view):
    frame=get(9,'deciles')
    frame=frame[frame['view'].eq(view)]
    label=model_name(frame.reference.iloc[0]) if view=='selected' else 'Joint inner selection   ·   outer-fold predictions'
    fig=create(9.4,4.35,'Wage errors by actual and predicted decile',label)
    ax=fig.subplots(1,2,sharey=True)
    fig.subplots_adjust(left=.106,right=.97,top=.735,bottom=.218,wspace=.115)
    for i,key in enumerate(('actual','predicted')):
        a=ax[i]
        style(a,'y')
        a.axhline(0,color=GRAY,ls='--',lw=.9)
        z=frame[frame.basis==key].sort_values('decile')
        a.plot(z.decile,z.mae_rm,marker='o',color=BLUE,ms=4.7,lw=2,label='Mean absolute error')
        a.plot(z.decile,z.bias_rm,marker='s',color=JADE,ms=4.2,lw=2,label='Mean prediction minus wage')
        a.set_title('Grouped by '+key+' wage',fontsize=11,weight='bold',loc='left',color=NAVY,pad=8)
        a.set_xticks(range(1,11))
        a.set_xlabel('Wage decile')
        a.margins(y=.13,x=.045)
    ax[0].set_ylabel('RM per month')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,frameon=False,fontsize=9.5)
    return image(fig,'deciles_'+view)

def bars(ax,labels,values,color):
    y=np.arange(len(values))
    style(ax)
    ax.barh(y,values,height=.56,color=color)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    end=max(1.,max(values))
    ax.set_xlim(0,1.36*end)
    for j,v in enumerate(values):
        ax.text(v+.025*end,j,f'{v:,.1f}',va='center',color=NAVY,fontsize=9.2)
    ax.locator_params(axis='x',nbins=4)
    ax.set_xlabel('Mean absolute value (RM)')

def contributions():
    f=get(9,'feature_contributions')
    q=get(9,'pair_interactions')
    f=f[f['view']=='selected'].sort_values('mean_abs_rm',ascending=False)
    q=q[q['view']=='selected'].nlargest(6,'mean_abs_rm')
    check(len(f)==9 and len(q)==6,'Missing Shapley rows')
    fig=create(9.7,5.08,'Which inputs affect predicted wages?',
               model_name(f.arm.iloc[0])+'   ·   600 outer-fold observations   ·   20 reference rows per fold')
    axes=fig.subplots(1,2)
    fig.subplots_adjust(left=.14,right=.98,top=.755,bottom=.14,wspace=.96)
    bars(axes[0],[NAMES[h] for h in f.feature],f.mean_abs_rm.to_numpy(),BLUE)
    bars(axes[1],[NAMES[a]+' × '+NAMES[b] for a,b in zip(q['first'],q.second)],q.mean_abs_rm.to_numpy(),JADE)
    axes[0].set_title('Shapley contributions',loc='left',fontsize=10.8,weight='bold',color=NAVY,pad=10)
    axes[1].set_title('Largest pair interaction indices',loc='left',fontsize=10.6,weight='bold',color=NAVY,pad=10)
    return image(fig,'shapley_effects')

def direction():
    z=get(9,'feature_levels')
    z=z[z['view']=='selected']
    fig=create(9.4,4.25,'How contributions vary with age and education',
               'Mean signed Shapley value within each displayed group. Only groups with at least 20 panel observations are shown.')
    axes=fig.subplots(1,2,sharey=True)
    fig.subplots_adjust(left=.108,right=.968,top=.731,bottom=.186,wspace=.14)
    for i,name in enumerate(('Age','Educational_Attainment')):
        q=z[z.feature==name].copy()
        q['level']=q.level.astype(str)
        order=['≤24','25–34','35–44','45–54','55+'] if i==0 else ['1','2','3','4']
        q=q.set_index('level').reindex(order)
        a=axes[i]
        style(a,'y')
        a.axhline(0,lw=1,color=GRAY)
        values=q.mean_rm.to_numpy()
        a.bar(np.arange(len(q)),values,width=.58,color=[BLUE if v>=0 else GOLD for v in values])
        ticks=[str(label)+'\n'+('n='+str(int(n)) if np.isfinite(n) else '–') for label,n in zip(q.index,q.n)]
        a.set_xticks(np.arange(len(q)),ticks)
        a.margins(y=.13)
        a.set_title(['Age (years)','Education level (ordered codes)'][i],fontsize=11,weight='bold',loc='left',color=NAVY,pad=9)
    axes[0].set_ylabel('Contribution (RM)')
    return image(fig,'shapley_direction')

def matched():
    f=get(9,'matched_contributions')
    f=f[f['view']=='selected'].sort_values('case_minus_control_rm')
    if f.empty:return None
    n=int(f.n_pairs.iloc[0])
    check(len(f)==9 and f.n_pairs.nunique()==1,'Matched panel incomplete')
    fig=create(8.7,4.7,'Differences in contributions within high-wage pairs',
               f'{n:,} pairs   ·   severely underestimated minus accurately predicted   ·   matched within fold and 5% of wage')
    a=fig.subplots()
    fig.subplots_adjust(left=.166,right=.962,top=.817,bottom=.15)
    style(a)
    a.axvline(0,color=GRAY,lw=1)
    y=np.arange(len(f))
    vals=f.case_minus_control_rm.to_numpy()
    a.barh(y,vals,height=.54,color=[JADE if v>=0 else GOLD for v in vals])
    span=max(1,max(abs(vals)))
    a.set_xlim(min(vals.min(),0)-.24*span,max(0,vals.max())+.24*span)
    for j,v in enumerate(vals):
        a.text(v+(.02 if v>=0 else -.02)*span,j,f'{v:+,.1f}',va='center',ha='left' if v>=0 else 'right',color=NAVY,fontsize=9)
    a.set_yticks(y,[NAMES[h] for h in f.feature])
    a.invert_yaxis()
    a.set_xlabel('Mean difference in contribution (RM)')
    return image(fig,'matched_contributions')

def run():
    import matplotlib as mpl
    with mpl.rc_context({'font.family':'DejaVu Sans','axes.unicode_minus':True,'font.size':10}):
        names=[log_gain(),correction(),deciles('selected'),deciles('joint'),contributions(),direction(),matched()]
    return [name for name in names if name is not None]
