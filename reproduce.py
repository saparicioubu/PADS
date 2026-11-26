import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.ndimage import label
from scipy.optimize import brentq
from scipy.integrate import quad
from pathlib import Path
import csv
P=Path(__file__).resolve().parent; F=P/'figures'; D=P/'data'; F.mkdir(exist_ok=True);D.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['EB Garamond','DejaVu Serif'],'axes.unicode_minus':False,'mathtext.fontset':'stix','font.size':10,'axes.labelsize':10,'axes.titlesize':10,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':150})
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def frac(t):
 t=np.asarray(t,dtype=float); z=np.abs(t); v=np.zeros_like(z); mid=(z>0)&(z<1);v[z==0]=.5;v[mid]=(np.arccos(z[mid])-z[mid]*np.arccosh(1/z[mid]))/np.pi;return np.where(t<0,1-v,v)
# Fig 1: landscapes and bifurcation
x=np.linspace(-1,1,401); a,d=np.meshgrid(x,x); mask=a*a+d*d>1
fig,axs=plt.subplots(1,3,figsize=(8.2,2.75),layout='constrained');k=.6
for ax,tau in zip(axs,[-.18,0,.36]):
 u=.5*(a*d-tau)**2+.5*k*(a-d)**2;u[mask]=np.nan
 im=ax.contourf(a,d,u,levels=np.linspace(0,.8,33),cmap='viridis_r',extend='max'); ax.contour(a,d,u,levels=[.005,.02,.08,.2,.4],colors='white',linewidths=.45,alpha=.8)
 aa=np.linspace(-1,1,17);A,B=np.meshgrid(aa,aa);ga=(A*B-tau)*B+k*(A-B);gd=(A*B-tau)*A-k*(A-B);valid=A*A+B*B<.97
 ax.quiver(A[valid],B[valid],-ga[valid],-gd[valid],color='#24313a',alpha=.7,scale=16,width=.003)
 ax.plot(0,0,'x' if tau>0 else 'o',color='#ffcc66',mec='#7b3000',ms=6,mew=1.2)
 if tau>0:ax.plot([-np.sqrt(tau),np.sqrt(tau)],[-np.sqrt(tau),np.sqrt(tau)],'o',mfc='white',mec='#242424',ms=6)
 ax.set(xlabel='HBA coordinate, a',xlim=(-1.03,1.03),ylim=(-1.03,1.03),aspect='equal',title=rf'$\tau={tau:g}$');ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1]);
axs[0].set_ylabel('HBD coordinate, d');fig.colorbar(im,ax=axs,shrink=.72,label='Design potential, U');save(fig,'fig1_landscape')
# Fig 2 phase diagram and volume
r=np.linspace(.005,1,401); t=np.linspace(-.5,.5,501);T,R=np.meshgrid(t,r); V=R*frac(2*T/R); C=np.where(T>R/2,0,np.where(T>0,2,1));
fig,axs=plt.subplots(1,2,figsize=(8.0,3.5),layout='constrained');cmap=ListedColormap(['#d9d9d9','#73a9c2','#d8a25c']);norm=BoundaryNorm([-.5,.5,1.5,2.5],3)
ax=axs[0];im=ax.pcolormesh(t,r,C,cmap=cmap,norm=norm,shading='auto');ax.plot(r/2,r,'k-',lw=1.1);ax.axvline(0,color='k',lw=.9,ls='--');ax.text(-.30,.65,'One connected\nregion',ha='center');ax.text(.16,.77,'Two regions',ha='center');ax.text(.37,.25,'Empty',ha='center');ax.set(title='(a) Feasible-set topology',xlabel=r'Minimum cooperative property, $\tau$',ylabel=r'Maximum burden, $\rho$')
ax=axs[1];im=ax.pcolormesh(t,r,V,cmap='viridis',vmin=0,vmax=1,shading='auto');ax.plot(r/2,r,'w-',lw=1);ax.axvline(0,color='w',lw=.8,ls='--');ax.set(title='(b) Accessible chemical measure',xlabel=r'Minimum cooperative property, $\tau$',ylabel=r'Maximum burden, $\rho$');fig.colorbar(im,ax=ax,label='Fraction of unit disk');save(fig,'fig2_phase')
# Fig 3 numerical convergence and feasible sets
cases=[(-.15,.8),(0,.8),(.15,.8),(.4,.8),(.43,.8)]
fig,axs=plt.subplots(2,3,figsize=(8,5.45),layout='constrained');
for ax,(tau,rho) in zip(axs.flat,cases):
 good=(a*a+d*d<=rho+1e-12)&(a*d>=tau-1e-12);ax.contour(a,d,a*a+d*d,levels=[rho],colors='#777777',linewidths=.8);ax.contourf(a,d,good.astype(float),levels=[.5,1.5],colors=['#247c91']);
 if np.isclose(tau,rho/2):ax.plot([-np.sqrt(rho/2),np.sqrt(rho/2)],[-np.sqrt(rho/2),np.sqrt(rho/2)],'o',color='#247c91',ms=4)
 ax.set(xlim=(-1,1),ylim=(-1,1),aspect='equal',title=rf'$\tau={tau:g},\ \rho={rho:g}$',xlabel='a',ylabel='d');ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1])
ax=axs.flat[-1]; rows=[]
for n in [51,101,201,401,801]:
 xx=np.linspace(-1,1,n);A,B=np.meshgrid(xx,xx);base=A*A+B*B<=1; errors=[]
 for tau,rho in cases[:3]:
  m=(A*A+B*B<=rho+1e-12)&(A*B>=tau-1e-12); val=m.sum()/base.sum();exact=float(rho*frac(2*tau/rho));nc=label(m)[1];rows.append((n,tau,rho,val,exact,nc));errors.append(abs(val-exact))
 ax.loglog(n,max(errors),'o',color='#176b82')
ax.set(title='Grid verification',xlabel='Grid points per axis',ylabel='Maximum absolute error');ax.grid(alpha=.25,which='both');save(fig,'fig3_validation')
with open(D/'grid_validation.csv','w') as f:
 w=csv.writer(f);w.writerow(['n','tau','rho','grid_fraction','analytic_fraction','4_neighbor_components']);w.writerows(rows)
# Fig 4: regular-solution model grounded in reported pure data; no fit
Rgas=8.314462618;Tm=np.array([309.72,452.41]);H=np.array([13620.,6320.]); xx=np.linspace(.001,.999,1999);O=np.linspace(-7000,0,201)
def branches(x,omega):
 return (H[0]+omega*(1-x)**2)/(H[0]/Tm[0]-Rgas*np.log(x)),(H[1]+omega*x*x)/(H[1]/Tm[1]-Rgas*np.log(1-x))
fig,axs=plt.subplots(1,2,figsize=(8,3.4),layout='constrained');rows2=[]
for omega,col in [(0,'#666666'),(-3000,'#317c9e'),(-6000,'#bb6b37')]:
 b1,b2=branches(xx,omega);xe=brentq(lambda x: branches(x,omega)[0]-branches(x,omega)[1],.000001,.999999);te=branches(xe,omega)[0];axs[0].plot(xx,np.maximum(b1,b2),color=col,label=rf'$\Omega={omega/1000:g}$ kJ mol$^{{-1}}$');axs[0].plot(xe,te,'o',color=col,ms=4); rows2.append((omega,xe,te))
axs[0].axhline(298.15,color='k',ls=':',lw=1,label='298.15 K');axs[0].set(xlabel='Menthol mole fraction',ylabel='Liquidus temperature (K)',title='(a) Conditional SLE model',ylim=(190,465));axs[0].legend(loc='upper right',frameon=False)
B1,B2=branches(xx[None,:],O[:,None]);L=np.maximum(B1,B2);im=axs[1].pcolormesh(xx,O/1000,L,cmap='viridis_r',shading='auto',vmin=200,vmax=440);axs[1].contour(xx,O/1000,L,levels=[298.15],colors='white',linewidths=1.5);axs[1].set(xlabel='Menthol mole fraction',ylabel=r'Interaction parameter, $\Omega$ (kJ mol$^{-1}$)',title='(b) Ambient liquid window');fig.colorbar(im,ax=axs[1],label='Liquidus (K)');save(fig,'fig4_sle')
with open(D/'sle_model.csv','w') as f:
 w=csv.writer(f);w.writerow(['omega_Jmol','x_menthol_eutectic','T_eutectic_K']);w.writerows(rows2)
# independent quadrature check, exact phase measure
for tau,rho in cases:
 if tau>0 and tau<rho/2:
  q=quad(lambda u: np.arccos(2*tau/u)/np.pi,2*tau,rho,epsabs=1e-11)[0];assert abs(q-rho*frac(2*tau/rho))<1e-8
print('grid last',rows[-3:]);print('SLE',rows2); print('phase fractions',[(t,r,float(r*frac(2*t/r))) for t,r in cases]);
# Discrete minimax communication height: exact Dijkstra on the discretised disk.
import heapq
barriers=[]; tau=.36; kap=.6
for n in [21,41,81,161,321]:
 xx=np.linspace(-1,1,n); A,B=np.meshgrid(xx,xx); V=.5*(A*B-tau)**2+.5*kap*(A-B)**2; valid=A*A+B*B<=1+1e-12
 start=(int(round(.2*(n-1))),)*2; end=(int(round(.8*(n-1))),)*2
 for neighbors in [4,8]:
  steps=[(1,0),(-1,0),(0,1),(0,-1)]
  if neighbors==8:steps += [(1,1),(-1,-1),(1,-1),(-1,1)]
  best=np.full((n,n),np.inf);best[start]=V[start];heap=[(V[start],*start)]
  while heap:
   h,i,j=heapq.heappop(heap)
   if h!=best[i,j]:continue
   if (i,j)==end:break
   for di,dj in steps:
    ii,jj=i+di,j+dj
    if 0<=ii<n and 0<=jj<n and valid[ii,jj]:
     nh=max(h,V[ii,jj])
     if nh<best[ii,jj]:best[ii,jj]=nh;heapq.heappush(heap,(nh,ii,jj))
  barriers.append((n,neighbors,best[end],best[end]-tau*tau/2))
with open(D/'graph_barriers.csv','w') as f:
 w=csv.writer(f);w.writerow(['n','neighbors','height','excess_over_continuous']);w.writerows(barriers)
fig,axs=plt.subplots(1,2,figsize=(8,3.25),layout='constrained');ax=axs[0]
for neighbors,color,marker in [(4,'#317c9e','o'),(8,'#b96c36','s')]:
 z=np.array([b for b in barriers if b[1]==neighbors]);ax.semilogx(z[:,0],z[:,2],marker=marker,color=color,label=f'{neighbors}-neighbour graph')
ax.axhline(tau*tau/2,ls='--',color='black',label='Continuous barrier');ax.set(xlabel='Grid points per axis',ylabel='Minimax height',title='(a) Graph accessibility');ax.legend(frameon=False)
ax=axs[1];zz=np.linspace(.0,.5,501);rr=[.4,.6,.8]
for rho,col in zip(rr,['#a25e3b','#317c9e','#347b67']):ax.plot(zz,np.maximum(2*zz-rho,0)**2/10,color=col,label=rf'$\rho={rho:g}$')
ax.set(xlabel=r'Minimum cooperative property, $\tau$',ylabel=r'Feasibility deficit, $\Delta$',title='(b) Incompatibility beyond boundary');ax.legend(frameon=False);save(fig,'fig4_graph');print('graph barriers',barriers)
