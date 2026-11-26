"""Finite-rate two-stage extraction, certificates, and independent verification.
No fitted DES data. All budgets are illustrative, as in advanced.py."""
from pathlib import Path
import csv
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
P=Path(__file__).parent
plt.rcParams.update({'font.family':['EB Garamond','DejaVu Serif'],'font.size':12,'axes.labelsize':12,'axes.titlesize':13,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
BUD=np.array([[12,2.5,.08],[9,3,.06],[100,5,.75],[1,0,.0075],[0,1,.015]])
E=.95

def coeff(D,K,alpha,sigma):
    q=1/E-1/alpha
    if q<=1e-14: return None,None
    return (1/alpha+1/sigma-1)/(q*np.stack([D,.5*D])),1/(q*sigma*np.stack([K,3*K]))

def windows(D,K,alpha=1.,sigma=1.,bud=BUD):
    D,K=np.broadcast_arrays(D,K)
    A,B=coeff(D,K,alpha,sigma)
    if A is None:return np.full_like(D,np.inf),np.full_like(D,-np.inf),np.zeros_like(D,dtype=bool)
    lo=A.max(axis=0);hi=np.full_like(lo,np.inf);ok=np.ones_like(lo,dtype=bool)
    for a,b,c in bud:
        for p,q in zip(A,B):
            if a>0 and b>0:
                v=c-a*p-b*q;dis=v*v-4*a*b*p*q;good=(v>0)&(dis>=0);s=np.sqrt(np.maximum(0,dis));den=np.where(good,v+s,1.)
                l=p+2*b*p*q/den;h=p+(v+s)/(2*a)
            elif a==0:
                good=c>b*q;l=p+np.divide(b*p*q,c-b*q,out=np.zeros_like(p),where=good);h=np.full_like(p,np.inf)
            else:
                good=c/a>p;l=p;h=np.full_like(p,c/a)
            lo=np.maximum(lo,l);hi=np.minimum(hi,h);ok &=good
    return lo,hi,ok&(hi>=lo)

def direct(D,K,alpha,sigma,bud=BUD):
    A,B=coeff(D,K,alpha,sigma)
    if A is None:return False
    low=A.max(); high=min(c/a for a,b,c in bud if a>0)
    if low>=high:return False
    def obj(phi):
        t=np.max(B*phi/(phi-A))
        return np.max((bud[:,0]*phi+bud[:,1]*t)/bud[:,2])-1
    r=minimize_scalar(obj,bounds=(np.nextafter(low,np.inf),high),method='bounded',options={'xatol':1e-14})
    return min(r.fun,obj(high))<=0

# independent recycle check via matrix exponential of two conservative balances.
def cycle_ode(D,K,phi,t,alpha,sigma):
    Ds=D/K
    # extraction: aqueous concentration, solvent concentration; volume water = 1.
    me=np.array([[-1,1/D],[1/phi,-1/(phi*D)]])
    e=expm(me*(-np.log1p(-alpha)/(1+1/(D*phi))))
    # stripping: strip liquid and solvent; volume strip liquid = t.
    ms=np.array([[-1,1/Ds],[t/phi,-t/(phi*Ds)]])
    s=expm(ms*(-np.log1p(-sigma)/(1+t/(phi*Ds))))
    # c_recycle = s[1,1]*(e[1,0]*1+e[1,1]*c_recycle)
    cin=s[1,1]*e[1,0]/(1-s[1,1]*e[1,1])
    water,loaded=e@np.array([1.,cin]); strip,recycled=s@np.array([0.,loaded])
    return 1-water,abs((1-water)-t*strip),abs(recycled-cin)

rng=np.random.default_rng(241125)
checks=[]
for i in range(400):
    D=10**rng.uniform(2,5);K=10**rng.uniform(1,4);phi=10**rng.uniform(-4,-1);t=10**rng.uniform(-4,-1);al=rng.uniform(.6,.999);si=rng.uniform(.6,.999)
    prediction=1/(1/al+(1/al+1/si-1)/(D*phi)+1/(si*K*t))
    independent,balance,recycle=cycle_ode(D,K,phi,t,al,si)
    checks.append([D,K,phi,t,al,si,prediction,independent,abs(prediction-independent),balance,recycle])
checks=np.asarray(checks); assert checks[:,8:].max()<2e-10
np.savetxt(P/'data/finite_rate_ode.csv',checks,delimiter=',',header='D,K,phi,t,alpha,sigma,E_analytical,E_ode,abs_error,water_strip_balance,recycle_balance',comments='')
val=[]
for i in range(600):
    D=10**rng.uniform(3,6);K=10**rng.uniform(np.log10(300),5);al=rng.uniform(.945,1);si=rng.uniform(.75,1)
    result=bool(windows(D,K,al,si)[2]);ref=direct(D,K,al,si);val.append([D,K,al,si,int(result),int(ref)])
assert all(a[-2]==a[-1] for a in val)
np.savetxt(P/'data/finite_rate_windows_validation.csv',val,delimiter=',',header='D,K,alpha,sigma,interval_feasible,direct_feasible',comments='')
D=np.geomspace(1e3,1e6,401);K=np.geomspace(300,1e5,401);X,Y=np.meshgrid(D,K)
alpha=np.array([.95,.955,.96,.965,.97,.975,.98,.985,.99,.995,1.]);sigmas=[.8,.9,1.]
fractions=np.array([[windows(X,Y,a,s)[2].mean() for a in alpha] for s in sigmas])
np.savetxt(P/'data/finite_rate_fractions.csv',np.c_[alpha,fractions.T],delimiter=',',header='capture_efficiency,strip_0.8,strip_0.9,strip_1.0',comments='')
# Worst corner of independent rectangular parameter intervals. Positive slopes only;
# scale nonzero budget slopes except hard equipment caps, reduce first three ceilings.
worst=BUD.copy();worst[:3,:2]*=1.10;worst[:3,2]*=.95
z0=windows(X,Y,1,1)[2];z1=windows(X,Y,.98,.90)[2];z2=windows(.9*X,.9*Y,.97,.85,worst)[2]
assert np.all(~z2|z1) and np.all(~z1|z0)
np.savez_compressed(P/'data/finite_rate_phase.npz',D=D,K=K,equilibrium=z0,finite=z1,robust=z2)
print('ODE max errors',checks[:,8:].max(axis=0),'interval validation',len(val))
print('fractions',list(zip(alpha,fractions[1])),'nested',z0.mean(),z1.mean(),z2.mean())
for al,si in [(1,1),(.99,.95),(.98,.9),(.97,.85),(.95,.9)]:
    lo,hi,ok=windows(20000.,10000.,al,si);print('reference',al,si,float(lo),float(hi),bool(ok))
print('reference worst',windows(18000.,9000.,.97,.85,worst))
fig,axs=plt.subplots(1,2,figsize=(8.5,3.85),layout='constrained')
ax=axs[0];status=z0.astype(int)+z1.astype(int)+z2.astype(int)
ax.pcolormesh(D,K,status,cmap=ListedColormap(['#eeeeee','#d6b88b','#92b4c4','#397d78']),vmin=-.5,vmax=3.5,shading='auto',rasterized=True)
for z,ls in [(z0,':'),(z1,'--'),(z2,'-')]: ax.contour(D,K,z.astype(float),[.5],colors='black',linewidths=.8,linestyles=ls)
ax.set(xscale='log',yscale='log',xlabel='Capture distribution ratio, $D_1$',ylabel='Capture-to-strip selectivity, $K_1$',title='(a) Nested feasibility regions')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc=c,label=l) for c,l in zip(['#eeeeee','#d6b88b','#92b4c4','#397d78'],['Excluded at equilibrium','Equilibrium only','Finite-rate, not robust','Robust finite-rate'])],loc='lower right',fontsize=8,framealpha=.95)
ax=axs[1]
for si,f,c in zip(sigmas,fractions,['#ad7452','#487c9d','#397d78']):ax.plot(alpha,100*f,'o-',ms=3,lw=1.5,color=c,label=f'Strip efficiency = {si:.1f}')
ax.set(xlabel='Extraction-stage efficiency',ylabel='Feasible grid fraction (%)',title='(b) Effect of incomplete equilibration',xlim=(.949,1.001),ylim=(0,52));ax.grid(alpha=.18);ax.legend(loc='upper left',fontsize=9,frameon=False)
fig.savefig(P/'figures/fig14_kinetics.pdf');fig.savefig(P/'figures/fig14_kinetics.png',dpi=300);plt.close(fig)
