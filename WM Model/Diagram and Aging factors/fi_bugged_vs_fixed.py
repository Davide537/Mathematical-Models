import numpy as np, matplotlib.pyplot as plt
from scipy.optimize import brentq
d=0.308
def phi(I,a,b):
    x=a*I-b; x=np.where(np.abs(x)<1e-9,1e-9,x)
    return x/(1-np.exp(-d*x))
def rheo(a,b): return brentq(lambda I: phi(I,a,b)-1,-1,2)
Y=(135,54)
fixed={0.5:{'MA':(140.265,53.254),'A':(132.136,44.551)},
       1.0:{'MA':(144.931,52.125),'A':(128.569,35.311)},
       1.5:{'MA':(149.060,50.665),'A':(124.669,26.473)}}
bug={0.5:{'MA':140.925,'A':144.036},1.0:{'MA':146.782,'A':152.931},1.5:{'MA':152.586,'A':161.726}}
FR={'MA':18.7,'A':28.6}; RB={'MA':-10.5,'A':-36.4}
col={'Y':'#666666','MA':'#257de0','A':'#f47230'}; name={'Y':'Young','MA':'Middle-aged','A':'Aged'}
I=np.linspace(0,1,801); rY=phi(I,*Y); IrY=rheo(*Y)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#999','axes.labelcolor':'#191919','xtick.color':'#666','ytick.color':'#666'})
fig,ax=plt.subplots(2,3,figsize=(13,7.5),sharex=True,sharey='row')
for j,p in enumerate([0.5,1.0,1.5]):
    a0,a1=ax[0,j],ax[1,j]
    a0.plot(I,rY,color=col['Y'],lw=2,label='Young')
    a1.axhline(0,color='#ccc',lw=1)
    for g in ['MA','A']:
        af,bf=fixed[p][g]; ab=bug[p][g]
        rf,rb=phi(I,af,bf),phi(I,ab,54)
        a0.plot(I,rf,color=col[g],lw=2,label=f'{name[g]} fixed')
        a0.plot(I,rb,color=col[g],lw=2,ls='--',label=f'{name[g]} bugged')
        m=I>IrY+0.02
        a1.plot(I[m],100*(rf[m]/rY[m]-1),color=col[g],lw=2)
        a1.plot(I[m],100*(rb[m]/rY[m]-1),color=col[g],lw=2,ls='--')
        a1.axhline(FR[g]*p,color=col[g],lw=1,ls=':')
        # rheobase markers
        a0.plot(rheo(af,bf),1,'o',ms=6,color=col[g],mec='white',mew=1.5,zorder=5,clip_on=False)
        a0.plot(rheo(ab,54),1,'s',ms=6,mfc='white',mec=col[g],mew=1.5,zorder=5,clip_on=False)
        print(p,g,'rheobase change fixed %.1f%%  bugged %.1f%%  (target %.1f%%)'%(
            100*(rheo(af,bf)/IrY-1),100*(rheo(ab,54)/IrY-1),RB[g]*p))
    a0.plot(IrY,1,'o',ms=6,color=col['Y'],mec='white',mew=1.5,zorder=5,clip_on=False)
    a0.set_title(f'perc = {p}',fontsize=11,color='#191919')
    a0.grid(color='#eee',lw=0.8); a1.grid(color='#eee',lw=0.8)
    a1.set_xlabel('Input current I (nA)')
ax[0,0].set_ylabel('Firing rate φ_E (Hz)'); ax[1,0].set_ylabel('Change vs Young (%)')
ax[0,0].set_ylim(0,None); ax[1,0].set_ylim(-5,160)
ax[1,2].text(0.02,FR['A']*1.5+4,'dotted = data FR % × perc',fontsize=8,color='#666')
h,l=ax[0,0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(0.5,1.0))
fig.text(0.5,0.935,'Markers at 1 Hz = model rheobase (● fixed, □ bugged).  Lower row starts just above the Young rheobase.',
         ha='center',fontsize=9,color='#666')
fig.tight_layout(rect=(0,0,1,0.92))
out='/home/user/Mathematical-Models/WM Model/Fig/FI aging/FI_bugged_vs_fixed.png'
fig.savefig(out,dpi=200); print(out)
