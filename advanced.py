"""Exact extraction/stripping process windows and numerical checks.
All coefficients are hypothetical; no chemical library or measured DES data.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
P=Path(__file__).parent
plt.rcParams.update({'font.family':['EB Garamond','DejaVu Serif'],'font.size':12,'axes.labelsize':12,'axes.titlesize':13,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'mathtext.fontset':'dejavusans'})
# φ: DES/water volume, t: fresh stripping liquid/water volume.
# positive budget slopes for φ and t; normalized exposure for H and E release cap.
budgets=np.array([[12,2.5,.08],[9,3,.06],[100,5,.75],[1,0,.0075],[0,1,.015]])
labels=['Cost','Climate','Human exposure','Release / circulation','Strip liquid']
L=19. # 95% removal for both pollutants

def limits(D,K):
    D,K=np.broadcast_arrays(D,K)
    A=np.stack([L/D,L/(.5*D)]); B=np.stack([L/K,L/(3*K)])
    # Intersect exact φ intervals for all pollutant/budget pairs.
    lo=np.max(A,axis=0);hi=np.full_like(lo,np.inf); allok=np.ones_like(lo,dtype=bool)
    for a,b,c in budgets:
        for p,q in zip(A,B):
            if a>0 and b>0:
                u=c-a*p-b*q; discr=u*u-4*a*b*p*q
                good=(u>0)&(discr>=0);s=np.sqrt(np.maximum(discr,0));den=np.where(good,u+s,1.)
                lower=p+2*b*p*q/den;upper=p+(u+s)/(2*a)
            elif a==0:
                good=c>b*q;lower=p+np.divide(b*p*q,c-b*q,out=np.zeros_like(p),where=good);upper=np.full_like(p,np.inf)
            else:
                good=c/a>p;lower=p;upper=np.full_like(p,c/a)
            allok &=good;lo=np.maximum(lo,lower);hi=np.minimum(hi,upper)
    return lo,hi,allok&(hi>=lo),A,B

def independent(D,K):
    A=np.array([L/D,L/(.5*D)]);B=np.array([L/K,L/(3*K)])
    low=max(A);high=.0075
    if low>=high:return False,np.inf
    def objective(phi):
        t=np.max(B*phi/(phi-A))
        return np.max((budgets[:,0]*phi+budgets[:,1]*t)/budgets[:,2])-1
    res=minimize_scalar(objective,bounds=(np.nextafter(low,np.inf),high),method='bounded',options={'xatol':1e-14})
    m=min(res.fun,objective(high))
    return m<=0,m
D=np.geomspace(1e3,1e6,401);K=np.geomspace(300,1e5,401);X,Y=np.meshgrid(D,K);lo,hi,ok,A,B=limits(X,Y)
# Independent bounded convex 1D minimisation; seeded random check and regular grid.
rng=np.random.default_rng(2026); checks=[]
for d,k in zip(10**rng.uniform(3,6,600),10**rng.uniform(np.log10(300),5,600)):
    l,h,o,*_=limits(d,k);p,m=independent(d,k);checks.append((d,k,bool(o),p,m))
assert all(o==p for d,k,o,p,m in checks)
np.savetxt(P/'data/strip_validation.csv',np.asarray(checks,float),delimiter=',',header='D1,K1,exact_feasible,numerical_feasible,max_budget_residual',comments='')
np.savez_compressed(P/'data/strip_phase.npz',D=D,K=K,feasible=ok,phi_low=lo,phi_high=hi)
# representative cases
cases=[(10000,10000),(100000,800),(10000,3000),(20000,10000)]
for d,k in cases:
 l,h,o,*_=limits(d,k);p,m=independent(d,k);print(d,k,float(l),float(h),bool(o),m)
print('grid fraction',ok.mean(),'validation',len(checks))
# figure: selectivity phase diagram + budget geometry + asymptotic cost bound
fig,axs=plt.subplots(1,2,figsize=(8.3,3.9),layout='constrained')
ax=axs[0];ax.pcolormesh(D,K,ok,cmap=ListedColormap(['#e6e6e6','#3f8588']),shading='auto',vmin=0,vmax=1);ax.contour(D,K,ok.astype(float),[.5],colors='black',linewidths=.85)
ax.axvline(2*L/.0075,color='#9b5b35',ls='--',lw=1);ax.axhline(L/.015,color='#9b5b35',ls=':',lw=1)
ax.set(xscale='log',yscale='log',xlabel='Capture distribution ratio, $D_1$',ylabel='Capture-to-strip selectivity, $K_1$',title='(a) Joint process feasibility');ax.text(1.4e5,2.8e4,'Feasible',color='white',ha='center',fontsize=12);ax.text(1.6e3,600,'Infeasible',fontsize=11)
d,k=20000,10000;l,h,o,A,B=limits(d,k);ax.plot(d,k,'o',mfc='white',mec='black',ms=6)
ax=axs[1];phi=np.linspace(.0001,.009,1800);valid=phi>max(A);tr=np.full((2,len(phi)),np.nan)
tr[:,valid]=B[:,None]*phi[None,valid]/(phi[None,valid]-A[:,None]);upper=np.minimum.reduce([(c-a*phi)/b for a,b,c in budgets if b>0]);upper=np.where(phi<=.0075,upper,np.nan)
req=np.maximum(tr[0],tr[1]);ax.fill_between(phi*100,req*100,upper*100,where=(req<=upper),color='#8bbcb6',alpha=.75,label='Joint operating window')
ax.plot(phi*100,tr[0]*100,color='#a65e37',lw=1.3,label='Pollutant 1');ax.plot(phi*100,tr[1]*100,color='#a65e37',ls='--',lw=1.3,label='Pollutant 2');ax.plot(phi*100,upper*100,color='#315a76',lw=1.6,label='Upper envelope')
ax.axvline(l*100,color='black',lw=.8,ls=':');ax.axvline(h*100,color='black',lw=.8,ls=':');ax.set(xlim=(0,.9),ylim=(0,1.7),xlabel='Circulating DES / feed water (%)',ylabel='Fresh strip liquid / feed water (%)',title='(b) Common operating window');ax.legend(loc='upper right',fontsize=9,frameon=True,facecolor='white',edgecolor='none',framealpha=1)
fig.savefig(P/'figures/fig11_cycle.png',dpi=400);fig.savefig(P/'figures/fig11_cycle.pdf');plt.close(fig)
# analytically optimal cost alone as a function of D and K, no other constraints
fig,axs=plt.subplots(1,2,figsize=(8.3,3.55),layout='constrained')
a,b,c=budgets[0]
ax=axs[0]
for k,col in zip([500,1000,3000,10000],['#9e573b','#c28751','#477b8a','#296456']):
 v=L*(np.sqrt(a/D)+np.sqrt(b/k))**2;ax.plot(D,v,label=f'$K={k:,}$',color=col,lw=1.6);ax.axhline(L*b/k,color=col,lw=.65,ls=':')
ax.axhline(c,color='black',ls='--',lw=1,label='Available cost budget');ax.set(xscale='log',yscale='log',xlabel='Capture distribution ratio, $D$',ylabel='Minimum variable cost (EUR/m³)',title='(a) Affinity cannot replace regeneration');ax.legend(frameon=False,fontsize=9,ncol=2)
ax=axs[1];k=3000;A=L/D;B=L/k;ratio=np.sqrt(A*b/(B*a));ph=A+np.sqrt(b*A*B/a);t=B+np.sqrt(a*A*B/b);ax.plot(D,100*ph,color='#315a76',label='DES circulation',lw=1.6);ax.plot(D,100*t,color='#a65e37',label='Strip liquid',lw=1.6);ax.axhline(100*B,color='#a65e37',ls=':',lw=1);ax.set(xscale='log',yscale='log',xlabel='Capture distribution ratio, $D$',ylabel='Optimal volume / feed water (%)',title='(b) Allocation at $K=3000$');ax.legend(frameon=False,fontsize=10)
from matplotlib.ticker import FuncFormatter
for ax in axs:ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))
fig.savefig(P/'figures/fig12_tradeoff.png',dpi=400);fig.savefig(P/'figures/fig12_tradeoff.pdf');plt.close(fig)
# Robust topology of five-family synthetic example: threshold filtration, not a chemical library.
from response_map import build_model
from types import SimpleNamespace
h=SimpleNamespace(**build_model(401))
upper=np.minimum.reduce([h.upC.min(axis=0),h.upE.min(axis=0),h.upH.min(axis=0)])
lower=h.lo.max(axis=0)
h.exact=np.maximum.reduce([h.static.max(axis=0),(lower-upper)/(2*h.scale),(lower-.05)/h.scale,-upper/h.scale])
from scipy.ndimage import label
thresholds=np.linspace(-.15,.25,161)
fractions=np.array([(h.exact<=v+1e-12).mean() for v in thresholds]); comps=np.array([label(h.exact<=v+1e-12)[1] for v in thresholds]); largest=[]
for v in thresholds:
 lab,n=label(h.exact<=v+1e-12); cnt=np.bincount(lab.ravel())[1:];largest.append(cnt.max()/h.exact.size if n else 0.)
np.savetxt(P/'data/margin_filtration.csv',np.c_[thresholds,fractions,comps,largest],delimiter=',',header='signed_threshold,accessible_fraction,components,largest_component_fraction',comments='')
print('threshold minimum',h.exact.min(),'components range',comps.min(),comps.max())
for v in [-.1,0,.1,.2]:
 z=h.exact<=v+1e-12; lab,n=label(z);print('threshold',v,z.mean(),n)
fig,axs=plt.subplots(1,2,figsize=(8.3,3.65),layout='constrained')
ax=axs[0];img=ax.contourf(h.u,h.u,np.clip(h.exact,-.15,.25),levels=np.linspace(-.15,.25,17),cmap='RdBu_r',extend='both');cs=ax.contour(h.u,h.u,h.exact,levels=[-.1,0,.1],colors=['#203f61','black','#714638'],linewidths=[1.1,1.6,1.1],linestyles=['--','-','--']);ax.clabel(cs,fmt={-.1:'-0.10',0:'0',.1:'+0.10'},fontsize=9);ax.set(xlabel='HBA descriptor, $a$',ylabel='HBD descriptor, $d$',title='(a) Signed feasibility landscape',aspect='equal');fig.colorbar(img,ax=ax,label='Common-operation margin')
ax=axs[1];ax.plot(thresholds,100*fractions,color='#315a76',lw=2,label='Total feasible measure');ax.plot(thresholds,100*np.array(largest),color='#a65e37',ls='--',lw=1.4,label='Largest connected component');ax.axvspan(-.1,.1,color='#888888',alpha=.12);ax.axvline(0,color='black',ls=':',lw=1);ax.set(xlabel='Permitted signed residual',ylabel='Accessible grid (%)',title='(b) Robustness filtration');ax.legend(frameon=False,fontsize=9,loc='upper left');ax2=ax.twinx();ax2.spines['right'].set_visible(True);ax2.step(thresholds,comps,color='#646464',alpha=.55,lw=.8,where='mid');ax2.set_ylabel('Connected components',color='#646464');ax2.set_ylim(0,max(comps)+.5);ax2.set_yticks(range(0,int(max(comps))+1)) if max(comps)<9 else None
fig.savefig(P/'figures/fig13_robustness.png',dpi=400);fig.savefig(P/'figures/fig13_robustness.pdf');plt.close(fig)
