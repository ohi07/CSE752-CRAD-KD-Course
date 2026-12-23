"""Standalone report builder. Uses saved predictions only. No model selection here."""
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

INK='#142B40'
BLUE='#005CA8'
GREEN='#00705B'
RUST='#B4450B'
ORDER=['CE','Vanilla','CWTM','CRAD']
LABEL=['CE','Vanilla KD','CWTM-KD','CRAD-KD']
COL=['#505866',BLUE,RUST,GREEN]
MARK=['o','s','^','D']
TITLE={'C100_IR1':'CIFAR-100  /  balanced','C100_IR50':'CIFAR-100  /  IR 50','C10_IR1':'CIFAR-10  /  balanced','C100_IR100':'CIFAR-100  /  IR 100'}
plt.rcParams.update({'font.size':9,'axes.titlesize':11,'axes.titleweight':'bold','axes.titlepad':10,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9DABB9','text.color':INK,
    'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'legend.frameon':False,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.axisbelow':True})
CM=LinearSegmentedColormap.from_list('ink',['#F6F8FB','#A1D6D0','#247E8D','#102C55'])

def export(fig,d,name):
    if 'smoke_only' in d.parts: fig.suptitle('SYNTHETIC CHECK ONLY',color=RUST)
    f=d/'figures'
    f.mkdir(exist_ok=True)
    for ext in ['pdf','png']:
        fig.savefig(f/(name+'.'+ext),dpi=400 if 'smoke_only' not in d.parts else 85,
                    bbox_inches='tight',pad_inches=.09,facecolor='white')
    plt.close(fig)

def chart(n=1,h=3.15):
    fig,axs=plt.subplots(1,n,figsize=(7.2,h),squeeze=False,layout='constrained')
    for ax in axs[0]: ax.grid(axis='y',color='#E1E7EB',lw=.65)
    return fig,axs[0]

def datafile(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def eda(d):
    z=np.load(d/'eda.npz')
    n=z['counts']
    fig,(a,b)=chart(2)
    a.bar(np.arange(len(n)),n,color=BLUE,width=.93)
    a.set(xlabel='Class ID',ylabel='Training images',title=TITLE[d.name],ylim=(0,max(n)*1.19))
    a.text(.98,.96,f'{n.sum():,} images',transform=a.transAxes,ha='right',va='top')
    for v,c,t,ls in zip(z['hist'],['#AB3028',GREEN,BLUE],['R','G','B'],['-','--',':']):
        b.plot(100*v/v.sum(),color=c,label=t,ls=ls,lw=1.4)
    b.set(title='Pixel intensity distribution',xlabel='Channel value',ylabel='Pixels (%)',xlim=(0,255))
    b.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.23))
    export(fig,d,'01_distribution')
    ids=np.linspace(0,len(n)-1,10,dtype=int)
    fig,axs=plt.subplots(2,5,figsize=(7.2,3.4),layout='constrained')
    for ax,i in zip(axs.flat,ids):
        ax.imshow(z['samples'][i],interpolation='nearest')
        ax.axis('off')
        ax.set_title(z['names'][i].replace('_',' ')+'  /  '+str(n[i]),fontsize=8,pad=4)
    fig.suptitle(TITLE[d.name]+'   |   Training examples and class sizes',fontsize=11)
    export(fig,d,'02_examples')

def metrics(logits,y):
    k=logits.shape[1]
    p=np.exp(logits.astype(float)-logits.max(1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    pred=p.argmax(1)
    ok=pred==y
    conf=p.max(1)
    cm=np.bincount(k*y+pred,minlength=k*k).reshape(k,k)
    rec=100*cm.diagonal()/cm.sum(1).clip(min=1)
    f1=200*cm.diagonal()/(cm.sum(1)+cm.sum(0)).clip(min=1)
    idx=np.minimum((conf*15).astype(int),14)
    bins=[]
    for j in np.unique(idx):
        m=idx==j
        bins.append([conf[m].mean()*100,ok[m].mean()*100,int(m.sum()),int(j)])
    x,a,w,_=np.array(bins).T
    top5=(np.argpartition(p,-5,axis=1)[:,-5:]==y[:,None]).any(1)
    ace=np.mean([abs(conf[g].mean()-ok[g].mean()) for g in np.array_split(conf.argsort(),min(15,len(y)))])
    score=dict(top1=100*ok.mean(),top5=100*top5.mean(),macro_F1=f1.mean(),balanced_acc=rec.mean(),
        ECE=np.average(abs(a-x),weights=w),ACE=100*ace,NLL=-np.log(p[np.arange(len(y)),y].clip(1e-300)).mean(),
        worst_class=rec.min(),bottom20=rec[np.argsort(rec)[:max(1,k//5)]].mean())
    return score,rec,cm,(x,a),ok,conf,bins

def summarize(d):
    z=np.load(d/'eda.npz')
    counts=z['counts']
    k=len(counts)
    ms=['Teacher']+ORDER+(['NoGCR'] if d.name=='C100_IR50' else [])
    scores,recs,bins,curves,rows,per={}, {}, [], {}, [], []
    groups=[counts>100,(counts>=20)&(counts<=100),counts<20]
    for m in ms:
        f=d/m
        t=np.load(f/'predictions.npz')
        y=t['labels']
        s,r,cm,curves[m],ok,conf,rel=metrics(t['logits'],y)
        if m=='Teacher':
            wrong=~ok
            high=wrong&(conf>=.9)
            target=y
            cal=metrics(t['logits']/t['temperature'],y)
            datafile(d/'temperature.csv',[dict(temperature=float(t['temperature']),raw_ECE=s['ECE'],
                 scaled_ECE=cal[0]['ECE'],raw_NLL=s['NLL'],scaled_NLL=cal[0]['NLL'])])
            curves['Scaled']=cal[3]
        assert np.array_equal(y,target)
        for key,mask in zip(['many','medium','few'],groups):
            s[key]=r[mask].mean() if mask.any() else None
        for key,mask in [('teacher_wrong',wrong),('confident_wrong',high)]:
            s[key+'_n']=int(mask.sum())
            s[key+'_recovered']=100*ok[mask].mean() if mask.any() and m!='Teacher' else None
        for key in ['noise_5','noise_10','noise_15']:
            s[key]=float(t[key]) if key in t else None
        s.update(json.loads((f/'done.json').read_text()))
        rows.append(dict(condition=d.name,method=m,**s))
        scores[m]=s
        recs[m]=r
        bins.extend(dict(method=m,bin=j,count=n,confidence=x,accuracy=a) for x,a,n,j in rel)
        per.extend(dict(method=m,id=i,name=z['names'][i],train=counts[i],recall=r[i]) for i in range(k))
        np.savetxt(f/'confusion_counts.csv',cm,fmt='%d',delimiter=',')
        if m=='CRAD':
            fig,(ax,)=chart(1,5)
            ax.grid(False)
            norm=cm*100/cm.sum(1,keepdims=True).clip(min=1)
            im=ax.imshow(norm,vmin=0,vmax=100,cmap=CM,interpolation='nearest')
            if k==10:
                ax.set_xticks(range(k),z['names'],rotation=45,ha='right')
                ax.set_yticks(range(k),z['names'])
                for i,j in np.ndindex(cm.shape):
                    ax.text(j,i,f'{norm[i,j]:.1f}',ha='center',va='center',fontsize=7,
                            color='white' if norm[i,j]>60 else INK)
            ax.set(xlabel='Predicted class',ylabel='True class',title=TITLE[d.name]+'   |   CRAD-KD')
            fig.colorbar(im,ax=ax,label='Within-class share (%)',shrink=.84)
            export(fig,d,'06_confusion')
    datafile(d/'per_class.csv',per)
    datafile(d/'reliability_bins.csv',bins)
    fig,(a,b)=chart(2,3.5)
    for m,c,l,mk in zip(ORDER,COL,LABEL,MARK):
        with (d/m/'history.csv').open() as f: h=list(csv.DictReader(f))
        v=[u for u in h if u['val_pct']]
        a.plot([int(u['epoch']) for u in v],[float(u['val_pct']) for u in v],color=c,label=l,marker=mk,ms=4)
        b.plot([int(u['epoch']) for u in h],[float(u['train_pct']) for u in h],color=c,marker=mk,markevery=5,ms=3)
    for ax,t in zip([a,b],['Validation','Training']):
        ax.set(title=t+' accuracy',xlabel='Epoch',ylabel='Top-1 (%)')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    a.legend(loc='upper center',bbox_to_anchor=(1.1,-.21),ncol=4,fontsize=8)
    export(fig,d,'03_learning')
    fig,(a,b)=chart(2,3.5)
    for ax,methods,labels,colors,title in [(a,ORDER,LABEL,COL,'Student reliability'),
              (b,['Teacher','Scaled'],['Raw','Calibrated'],[BLUE,RUST],'Teacher calibration')]:
        ax.plot([0,100],[0,100],'--',color='#737F88',lw=1)
        for m,l,c,mk in zip(methods,labels,colors,MARK):
            ax.plot(*curves[m],label=l,color=c,marker=mk,ms=3,lw=1.2)
        ax.set(xlim=(-2,102),ylim=(-2,102),xlabel='Mean confidence (%)',ylabel='Observed accuracy (%)',title=title)
        ax.legend(ncol=2,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.22))
    export(fig,d,'04_reliability')
    fig,(ax,)=chart(1,2.8)
    gain=recs['CRAD']-recs['Vanilla']
    ax.bar(range(k),gain,color=np.where(gain>=0,GREEN,RUST),width=.85)
    ax.axhline(0,color=INK,lw=.8)
    if k==10: ax.set_xticks(range(k),z['names'],rotation=25,ha='right')
    ax.set(title=TITLE[d.name]+'   |   CRAD-KD minus Vanilla KD',ylabel='Recall change (pp)',xlabel='Class ID' if k==100 else '')
    export(fig,d,'05_recall_change')
    if scores['CRAD']['noise_5'] is not None:
        fig,(a,b)=chart(2,3.35)
        for m,c,l,mk in zip(ORDER,COL,LABEL,MARK):
            s=scores[m]
            a.plot([0,.05,.1,.15],[s[t] for t in ('top1','noise_5','noise_10','noise_15')],marker=mk,color=c,label=l)
        a.set(title='Gaussian noise',xlabel='Noise SD on [0, 1]',ylabel='Top-1 (%)')
        a.legend(fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.23))
        values=[scores[m]['teacher_wrong_recovered'] for m in ORDER]
        bars=b.bar(range(4),[v or 0 for v in values],color=COL)
        b.bar_label(bars,labels=[f'{v:.1f}' if v is not None else 'n/a' for v in values],padding=3)
        b.set_xticks(range(4),LABEL,rotation=28,ha='right')
        b.set(title=f'Teacher errors (n = {wrong.sum():,})',ylabel='Correct student predictions (%)')
        b.margins(y=.25)
        export(fig,d,'07_robustness')
    if 'NoGCR' in scores:
        fig,(a,b)=chart(2,3.45)
        for i,(m,c,l) in enumerate(zip(ORDER,COL,LABEL)):
            a.bar(np.arange(3)+(i-1.5)*.2,[scores[m][key] or 0 for key in ('many','medium','few')],width=.19,color=c,label=l)
        a.set_xticks(range(3),['>100','20 to 100','<20'])
        a.set(title='Recall by training frequency',ylabel='Mean recall (%)',xlabel='Images per class')
        a.legend(loc='upper center',bbox_to_anchor=(.5,-.23),ncol=2,fontsize=8)
        keys=['top1','macro_F1','ECE','few']
        diff=[(scores['CRAD'][x] or 0)-(scores['NoGCR'][x] or 0) for x in keys]
        b.grid(False)
        bars=b.barh(range(4),diff,color=BLUE,height=.55)
        b.axvline(0,color=INK,lw=.9)
        b.bar_label(bars,fmt='%+.2f',padding=4,fontsize=8)
        b.set_yticks(range(4),['Top-1','Macro F1','ECE','Few-shot'])
        b.set(title='Full minus no GCR',xlabel='Change (pp), lower ECE is better')
        b.margins(x=.45)
        export(fig,d,'08_ablation')
    return rows

def report(out):
    rows=[]
    for case in TITLE:
        d=out/case
        if not (d/'eda.npz').exists(): continue
        eda(d)
        if all((d/m/'done.json').exists() for m in ['Teacher']+ORDER+(['NoGCR'] if case=='C100_IR50' else [])):
            rows+=summarize(d)
    if not rows:return
    datafile(out/'results.csv',rows)
    fig,axs=chart(3,3.5)
    for ax,key,t in zip(axs,['top1','macro_F1','ECE'],['Top-1 (%)','Macro F1 (%)','ECE (%)  /  lower is better']):
        mat=np.array([[r[key] for r in rows if r['method']==m] for m in ORDER])
        ax.grid(False)
        if key=='ECE': cm=CM.reversed()
        else: cm=CM
        im=ax.imshow(mat,cmap=cm,aspect='auto',vmin=0,vmax=max(mat.max(),.01))
        for i,j in np.ndindex(mat.shape):
            v=mat[i,j]
            rgb=im.cmap(im.norm(v))[:3]
            lum=np.dot([((u+.055)/1.055)**2.4 for u in rgb],[.2126,.7152,.0722])
            ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if lum<.18 else '#071420',fontsize=8)
        ax.set_yticks(range(4),LABEL if ax is axs[0] else ['']*4)
        ax.set_xticks(range(mat.shape[1]),[r['condition'].replace('_',' / ') for r in rows if r['method']=='CE'],rotation=40,ha='right',fontsize=8)
        ax.set_title(t,fontsize=9)
        ax.tick_params(length=0)
    export(fig,out,'00_comparison')
    with (out/'paper_table.tex').open('w') as f:
        print(r'\begin{tabular}{llrrrr}',file=f)
        print(r'Condition & Model & Top-1 & Macro F1 & ECE & NLL \\ \hline',file=f)
        for r in rows:
            vals=[r['condition'].replace('_',' '),dict(zip(ORDER,LABEL)).get(r['method'],r['method'])]
            print(' & '.join(vals+[f'{r[key]:.2f}' for key in ['top1','macro_F1','ECE','NLL']])+r' \\',file=f)
        print(r'\end{tabular}',file=f)
