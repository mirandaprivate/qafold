"""A single cross section. No point can be populated from an extrapolation."""
from pathlib import Path
from matplotlib import pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FixedFormatter,NullLocator
from math import log10,ceil,floor
import numpy as np

SHOW = [
    ('qa64','QAFold'), ('direct','Ligero-QA'), ('quasar','Quasar'),
    ('brakedown','Brakedown'), ('basefold','BaseFold-RS'),
    ('hyperfold-qa','HyperFold-QA'), ('beep-qa','HF-QA + BEEP'),
    ('hyperfold-rs','HyperFold-RS'), ('beep-rs','HF-RS + BEEP'),
    ('spinfold-passive','SPINFold'), ('flock','Flock'), ('tensor-binius','Binius TensorPCS'),
    ('p3-whir','Boolean WHIR'), ('p3-fri','FRI-Binius (94 bits)'),
    ('spin-imt','SPIN-Brakedown IMT'), ('spin-turbo','SPIN-Brakedown Turbo'),
    ('binary-qafold','Binary-QAFold'), ('castor','Castor'), ('binary-hyperfold','Binary HyperFold'),
]
FEATURED = {'qa64', 'binary-qafold', 'spinfold-passive'}
GROUPS = {'featured':('#00665d','D','SwitchFold variants'), 'M127':('#345383','o','M127 controls'),
          'B128':('#78499a','^','Binary 128-bit symbols'), 'bits':('#ab4b12','s','Packed bits')}


def figure(t,out):
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.35,'pdf.fonttype':42,
                         'axes.linewidth':.4,'xtick.major.size':2.3,'xtick.major.width':.5,
                         'axes.unicode_minus':False,'pdf.compression':9})
    rows=SHOW
    assert all(t[n]['status']=='measured' for n,_ in rows)
    assert set(t)-{key for key,_ in rows}=={'b3','ligero','owned'}
    assert all(t[n]['input_gib']==16 and t[n]['workers']==32 and t[n]['trials'] in (3,6) and t[n]['scope']=='pcs' for n,_ in rows)
    nrows=len(rows)
    fig,axes=plt.subplots(1,3,figsize=(7.05,1.05+.148*nrows),sharey=True)
    fig.subplots_adjust(left=.251,right=.989,bottom=.156,top=.915,wspace=.125)
    panels=[('prover_s','Prover time (s)'),('proof_mib','Opening size (MiB)'),('verify_ms','Verification (ms)')]
    for j,(ax,(key,title)) in enumerate(zip(axes,panels)):
        vals=[t[n][key] for n,_ in rows]
        logs=np.log10(vals)
        lo=min(logs)-.16
        hi=max(logs)+.15
        if j==0:
            lo=min(lo,log10(min(t[n]['min_s'] for n,_ in rows))-.09)
            hi=max(hi,log10(max(t[n]['max_s'] for n,_ in rows))+.09)
        ticks=[]
        for i in range(floor(lo),ceil(hi)):
            for a in ((1,2,5) if hi-lo<1.95 else (1,3) if hi-lo<3.2 else (1,)):
                val=a*10**i
                if lo+.01<log10(val)<hi-.01:ticks.append(val)
        ax.set_xscale('log')
        ax.set_xlim(10**lo,10**hi)
        ax.set_ylim(nrows-.5,-.5)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([f'{x:g}' for x in ticks]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(range(nrows),[label for _,label in rows])
        ax.tick_params(axis='y',length=0,pad=4,labelsize=7.4)
        ax.tick_params(axis='x',labelsize=7.2,pad=2,color='#637387')
        ax.grid(axis='x',lw=.46,color='#c9d3de',zorder=1)
        ax.set_title(title,fontweight='semibold',pad=5,fontsize=8.5)
        for edge in ('left','top','right'):ax.spines[edge].set_visible(False)
        ax.spines['bottom'].set_color('#637387')
        prev=None
        for i,(n,_) in enumerate(rows):
            r=t[n]
            featured=n in FEATURED
            if prev and prev!=r['group']:
                ax.axhline(i-.5,color='#8493a5',lw=.5)
            prev=r['group']
            if featured or i%2==0:
                ax.axhspan(i-.49,i+.49,facecolor='#dff2ee' if featured else '#f1f4f7',zorder=0)
            color,marker,_=GROUPS['featured' if featured else prev]
            ax.plot(r[key],i,color=color,marker=marker,ms=5.3 if featured else 4.7,mew=.45,
                    mec='white',linestyle='none',zorder=4)
            toward_left=(log10(r[key])-lo)/(hi-lo)>.64
            background='#dff2ee' if featured else ('#f1f4f7' if i%2==0 else '#ffffff')
            ax.annotate(f'{r[key]:.3f}',xy=(r[key],i),xytext=((-4.5 if toward_left else 4.5),0),
                        textcoords='offset points',va='center',ha='right' if toward_left else 'left',
                        color='#004d46' if featured else '#202f3d',fontsize=6.9,
                        bbox=dict(boxstyle='square,pad=.06',ec='none',fc=background),
                        fontweight='bold' if featured else 'normal',zorder=5)
        if j==0:
            for (n,_),label in zip(rows,ax.get_yticklabels()):
                if n in FEATURED:
                    label.set_fontweight('bold')
                    label.set_color(GROUPS['featured'][0])
    items=[Line2D([0],[0],ls='none',marker=shape,color=color,label=legend,markersize=5)
           for color,shape,legend in GROUPS.values()]
    fig.legend(handles=items,ncol=4,loc='lower center',bbox_to_anchor=(.5,.005),
               frameon=False,handlelength=.9,columnspacing=1.85,handletextpad=.38,fontsize=7.6)
    fig.savefig(out/'pcs-m127.pdf',metadata={'CreationDate':None,'ModDate':None,'Creator':'SwitchFold artifact'})
    fig.savefig(out/'pcs-m127.png',dpi=300)
    plt.close(fig)
