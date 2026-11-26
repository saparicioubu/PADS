import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.integrate import quad
from scipy.ndimage import label
from pathlib import Path
import csv
P=Path(__file__).parent; F=P/'figures'; D=P/'data'
plt.rcParams.update({'font.family':['EB Garamond','DejaVu Serif'],'axes.unicode_minus':False,'font.size':12,'axes.labelsize':12,'axes.titlesize':12,'legend.fontsize':10,'pdf.fonttype':42,'mathtext.fontset':'stix','axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight'); fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight'); plt.close(fig)
def bounds(t,r):
 disc=np.sqrt(np.maximum(0,r*r-4*t*t));return np.sqrt(np.maximum(0,(r-disc)/2)),np.sqrt((r+disc)/2)
def v3(t,r,l):
 if t<=0 or t>=r/2:return 0. if t>=r/2 else np.nan
 L,H=bounds(t,r)
 def A(z):return .5*(z*np.sqrt(max(0,r-z*z))+r*np.arcsin(np.clip(z/np.sqrt(r),-1,1)))-t*np.log(z)
 def V(lo,hi):return max(0,A(hi)-A(lo)) if hi>lo else 0.
 return (V(max(L,l),H)+V(L,min(H,-l)))/np.pi
r=.8; t=np.linspace(.001,.4,400); ell=np.linspace(-.9,.9,401); T,L=np.meshgrid(t,ell); a0,a1=bounds(T,r); C=(L<=a1).astype(int)+(L<=-a0).astype(int)
def anti(z):
 z=np.clip(z,1e-15,np.sqrt(r));return .5*(z*np.sqrt(np.maximum(0,r-z*z))+r*np.arcsin(z/np.sqrt(r)))-T*np.log(z)
lo=np.maximum(a0,L);hi=np.minimum(a1,-L)
V=(np.where(a1>lo,anti(a1)-anti(lo),0)+np.where(hi>a0,anti(hi)-anti(a0),0))/np.pi
V=np.maximum(V,0)
fig,axs=plt.subplots(1,2,figsize=(8.1,3.55),layout='constrained')
cm=ListedColormap(['#d9d9d9','#78a5bf','#d9a35f']); im=axs[0].pcolormesh(t,ell,C,cmap=cm,norm=BoundaryNorm([-.5,.5,1.5,2.5],3),shading='auto',rasterized=True);lo,hi=bounds(t,r); axs[0].plot(t,-lo,'k-',lw=1);axs[0].plot(t,hi,'k-',lw=1);axs[0].text(.16,-.68,'Two families',ha='center');axs[0].text(.16,.18,'One family',ha='center');axs[0].text(.35,.865,'Empty',ha='center');
for ax in axs:ax.set(xlabel=r'Cooperative threshold, $\tau$',ylabel=r'Component lower bound, $\ell$',ylim=(-.9,.9),xlim=(0,.4))
axs[0].set_title('(a) Functional topology');im=axs[1].pcolormesh(t,ell,V,cmap='viridis',shading='auto',rasterized=True,vmin=0,vmax=.4);axs[1].set_title('(b) Accessible fraction');fig.colorbar(im,ax=axs[1],label='Fraction of unit disk');save(fig,'fig6_third')
rows=[]
for tt,ll in [(.15,-.6),(.15,-.2),(.15,0),(.15,.7),(.15,.9),(.35,-.4),(.35,0)]:
 lo,hi=bounds(tt,r);v=v3(tt,r,ll);q=0
 for a,b in [(max(lo,ll),hi),(lo,min(hi,-ll))]:
  if b>a:q+=quad(lambda z:np.sqrt(r-z*z)-tt/z,a,b,epsabs=1e-12)[0]/np.pi
 assert abs(q-v)<1e-10
 rows.append((tt,r,ll,int(ll<=hi)+int(ll<=-lo),v,q))
with open(D/'three_property_validation.csv','w') as f:
 w=csv.writer(f);w.writerow(['tau','rho','ell','components','analytic_fraction','quadrature_fraction']);w.writerows(rows)
# Retrospective data, Abdallah et al. Table 2, 298 K; each pair has its own reported ratio.
name=['Men:Bor','Men:Cam','Thy:Bor','Thy:Cam']; ratio=['7:3','3:2','7:3','1:1']; eta=np.array([128.07,19.23,45.63,21.10]); etae=np.array([.24,.01,.20,.02]); den=np.array([.9152,.9178,.9716,.9675]); dene=np.array([.0005,.0001,.0001,.0001]); sig=np.array([29.04,29.41,31.75,30.35]); sige=np.array([.03,.08,.01,.06]); denp=np.array([1.1116,1.1063,1.1500,1.1350]);
with open(D/'terpene_published_table2.csv','w') as f:
 w=csv.writer(f);w.writerow(['formulation','ratio','eta_mPa_s','reported_eta_spread','density_g_mL','reported_density_spread','surface_tension_mN_m','reported_surface_tension_spread','predicted_density_g_mL','source_DOI']);w.writerows(zip(name,ratio,eta,etae,den,dene,sig,sige,denp,['10.3390/molecules26061801']*4))
E=np.linspace(10,140,521); R=np.linspace(.90,1.17,541); X,Y=np.meshgrid(E,R); n=((eta[None,None,:]<=X[:,:,None])&(den[None,None,:]<=Y[:,:,None])).sum(axis=2); npred=((eta[None,None,:]<=X[:,:,None])&(denp[None,None,:]<=Y[:,:,None])).sum(axis=2)
fig,axs=plt.subplots(1,3,figsize=(9.1,3.15),layout='constrained',gridspec_kw={'width_ratios':[1,1,.9]}); cm=ListedColormap(['#e9e9e9','#cfdfeb','#8eb8c9','#4f879f','#21526e']);norm=BoundaryNorm(np.arange(-.5,5.5),5)
for ax,arr,title in [(axs[0],n,'(a) Measured density'),(axs[1],npred,'(b) Predicted density')]:
 im=ax.pcolormesh(E,R,arr,cmap=cm,norm=norm,shading='auto',rasterized=True);ax.plot(50,.98,'o',mfc='#ce7e37',mec='black',ms=5);ax.set(title=title,xlabel=r'$\eta_{\max}$ (mPa s)',ylabel=r'$\rho_{\max}$ (g mL$^{-1}$)',xlim=(10,140),ylim=(.9,1.17));ax.set_xticks([20,60,100,140]);ax.set_yticks([.90,1.00,1.10]);
fig.colorbar(im,ax=axs[:2],ticks=range(5),label='Feasible formulations',shrink=.8)
ax=axs[2];y=np.arange(4);ax.plot(den,y,'o',label='Measured',color='#21526e');ax.plot(denp,y,'s',label='Predicted',color='#b36b36');
for i in y:ax.plot([den[i],denp[i]],[i,i],color='.65',lw=1)
ax.axvline(.98,color='black',ls='--',lw=1);ax.set(yticks=y,yticklabels=name,xlabel=r'Density (g mL$^{-1}$)',title='(c) Density discrepancy',xlim=(.88,1.18));ax.invert_yaxis();save(fig,'fig7_empirical')
print('3D',rows);print('log eta contrast', np.log(eta[0])-np.log(eta[1])-np.log(eta[2])+np.log(eta[3]));print('density error',denp-den);print('fractions', [(e,d,((eta<=e)&(den<=d)).sum(),((eta<=e)&(denp<=d)).sum()) for e,d in [(50,.98),(25,.98),(50,.95),(130,.98)]])
