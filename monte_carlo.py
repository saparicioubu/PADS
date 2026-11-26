"""Monte Carlo checks and stochastic functional-space stress tests.
All probabilities are conditional on declared synthetic error laws; not DES safety data.
Run from any directory; no external input required except holistic.py (shared model).
"""
from pathlib import Path
import numpy as np, csv, math
from scipy.ndimage import label
from scipy.stats import beta, norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':['EB Garamond','DejaVu Serif'],'font.size':12,'mathtext.fontset':'stix','axes.labelsize':12,'axes.titlesize':13,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
def save(name,rows,head):
    np.savetxt(P/'data'/name,rows,delimiter=',',header=head,comments='')
def figsave(fig,name):
    for ext in ['pdf','png']: fig.savefig(P/'figures'/f'{name}.{ext}',dpi=300)
    plt.close(fig)
def wilson(k,n):
    p=k/n; z=norm.ppf(.975); d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h
# Independent integration of the analytical disk example; conditional radial sampling
rng=np.random.default_rng(2601125); rho=.8; taus=[.15,.35,.39,.399,.3999]; n=200000; reps=32
rows=[]; raw=[]
for tau in taus:
    z=2*tau/rho; exact=rho/np.pi*(np.arccos(z)-z*np.arccosh(1/z))
    vals=[];cond=[]
    for rep in range(reps):
        u=rng.random(n); angle=rng.uniform(0,2*np.pi,n)
        crude=np.mean((u<=rho)&(u*np.sin(2*angle)/2>=tau))
        # integrate angular probability exactly; sample radial square conditional on 2tau<=u<=rho
        uc=rng.uniform(2*tau,rho,n); val=(rho-2*tau)*np.arccos(np.clip(2*tau/uc,0,1))/np.pi
        vals.append(crude);cond.append(val.mean());raw.append([tau,rep,crude,val.mean()])
    vals=np.array(vals);cond=np.array(cond)
    rows.append([tau,exact,vals.mean(),np.sqrt(np.mean((vals-exact)**2)),np.mean(vals==0),cond.mean(),np.sqrt(np.mean((cond-exact)**2)),(rho-2*tau)])
rows=np.array(rows); save('mc_disk_summary.csv',rows,'tau,exact,crude_mean,crude_rmse,zero_fraction,conditional_mean,conditional_rmse,radial_interval');save('mc_disk_replicates.csv',raw,'tau,replicate,crude,conditional')
print('DISK',rows,flush=True)
fig,axs=plt.subplots(1,2,figsize=(8.5,3.6),layout='constrained'); x=.4-rows[:,0]
ax=axs[0];ax.loglog(x,rows[:,1],'k-',label='Exact measure');ax.loglog(x,rows[:,2],'o',mfc='none',color='#a76d46',label='Crude MC, mean');ax.loglog(x,rows[:,5],'x',color='#257b76',label='Conditional MC, mean');ax.set(xlabel='Distance to extinction, $0.4-\\tau$',ylabel='Feasible probability',title='(a) Rare functional regions');ax.legend(fontsize=9,frameon=False);ax.grid(alpha=.18)
ax=axs[1];ax.loglog(x,rows[:,3]/rows[:,1],'o-',color='#a76d46',label='Crude MC');ax.loglog(x,rows[:,6]/rows[:,1],'s-',color='#257b76',label='Conditional MC');ax.axhline(1,color='0.4',ls=':',lw=1);ax.set(xlabel='Distance to extinction, $0.4-\\tau$',ylabel='Relative RMSE',title='(b) Sampling error');ax.legend(fontsize=9,frameon=False);ax.grid(alpha=.18)
from matplotlib.ticker import FuncFormatter
for ax in axs:
    for axis in (ax.xaxis,ax.yaxis): axis.set_major_formatter(FuncFormatter(lambda v,pos: f'{v:.0e}'))
figsave(fig,'fig16_mc_disk')
# Load just the common response map, before any computations/plots of holistic.py.
# Use the common response map at the declared grid resolution.
from response_map import build_model
ns=build_model(201)
sta=ns['static'];A=ns['lo'].max(axis=0); C=ns['upC'].min(axis=0); H=ns['upH'].min(axis=0); G=ns['upE'].min(axis=0); s=ns['scale'];a=ns['a'];d=ns['d'];sh=a.shape; cap=.05
# Five biases shared spatially and across feed scenarios. Positive bias tightens every constraint in that family.
def surfaces(b):
    low=np.maximum(0,A+s*b[1]); high=np.minimum.reduce([C-s*b[2],H-s*b[3],G-s*b[4],np.full(sh,cap)])
    gate=np.all(sta+b[:,None,None]<=0,axis=0)
    return gate&(low<=high),low,high,gate
nom,_,_,_=surfaces(np.zeros(5));assert nom.sum()>0
R=2000; sig=.1; corrs=[-.2,0.,.6]; summary=[]; allrows=[]; maps=[]; draws={}
for corr in corrs:
    rng=np.random.default_rng(261000+int((corr+1)*100));cov=sig**2*((1-corr)*np.eye(5)+corr*np.ones((5,5)));bs=rng.multivariate_normal(np.zeros(5),cov,size=R);draws[corr]=bs
    counts=np.zeros(sh,dtype=np.int32);areas=[];comps=[];largest=[]
    for b in bs:
        ok,*_=surfaces(b);counts+=ok; lab,ncomp=label(ok);areas.append(ok.mean());comps.append(ncomp);largest.append(np.bincount(lab.ravel())[1:].max()/ok.size if ncomp else 0.)
    areas=np.array(areas);comps=np.array(comps);largest=np.array(largest);q=counts/R; maps.append(q);exist=(areas>0).sum(); ci=wilson(exist,R)
    assert abs(q.mean()-areas.mean())<1e-12
    summary.append([corr,exist/R,*ci,areas.mean(),areas.std(ddof=1)/np.sqrt(R),*np.quantile(areas,[.05,.5,.95]),(comps>=2).mean(),largest.mean(),q.max(),(q>=.95).mean()])
    allrows.extend([[corr,i,*b,ar,co,lg] for i,(b,ar,co,lg) in enumerate(zip(bs,areas,comps,largest))])
summary=np.array(summary);maps=np.array(maps);save('mc_landscape_summary.csv',summary,'rho,p_exists,ci_low,ci_high,mean_area,se_mean_area,q05_area,median_area,q95_area,p_multiple,mean_largest,max_point_probability,area_q95');save('mc_landscape_draws.csv',allrows,'rho,draw,bP,bA,bC,bH,bE,area,components,largest_area')
np.savez_compressed(P/'data/mc_landscape_maps.npz',a=a,d=d,q=maps,nominal=nom,corrs=corrs)
print('LANDSCAPES',summary,flush=True)
# Train selection of formulation and fixed phi using independent pilot draws at rho=.6.
# Use q landscape from first 2000 draws, pick max with most negative nominal margin tie break.
q=maps[2];idx=np.unravel_index(np.argmax(q),sh); nominal_margin=np.maximum.reduce([sta.max(axis=0),(A-np.minimum.reduce([C,H,G]))/(2*s),(A-cap)/s,-np.minimum.reduce([C,H,G])/s]); idx0=np.unravel_index(np.argmin(nominal_margin),sh)
def intervals(bs,idx):
    low=np.maximum(0,A[idx]+s*bs[:,1]);high=np.minimum.reduce([C[idx]-s*bs[:,2],H[idx]-s*bs[:,3],G[idx]-s*bs[:,4],np.full(len(bs),cap)])
    good=np.all(sta[:,idx[0],idx[1]][None,:]+bs<=0,axis=1)&(low<=high)
    return low,high,good
rng=np.random.default_rng(876013);cov=sig**2*(.4*np.eye(5)+.6*np.ones((5,5)));test=rng.multivariate_normal(np.zeros(5),cov,size=100000);out=[]
for name,i in [('probability-selected',idx),('nominal-margin-selected',idx0)]:
    l,h,g=intervals(draws[.6],i); phis=np.linspace(0,cap,2001); # exact fixed-phi feasibility counts over grid, training only
    counts=np.searchsorted(np.sort(l[g]),phis,side='right')-np.searchsorted(np.sort(h[g]),phis,side='left'); phi=phis[counts.argmax()]
    l,h,g=intervals(test,i); fixed=g&(l<=phi)&(phi<=h); k=g.sum();kf=fixed.sum();assert kf<=k
    rec=[a[i],d[i],phi,k/len(test),*wilson(k,len(test)),kf/len(test),*wilson(kf,len(test))];out.append(rec);print('SELECT',name,rec,flush=True)
save('mc_holdout.csv',out,'a,d,phi_fixed,p_adaptive,adaptive_lo,adaptive_hi,p_fixed,fixed_lo,fixed_hi')
# At fixed chosen operating point under rho=0, independent normal CDF product is exact;
# compare with independent 100k direct draws and marginal estimates.
phi=out[0][2];i=idx;lim= -sta[:,i[0],i[1]].copy();lim[1]=min(lim[1],(phi-A[i])/s);lim[2]=min(lim[2],(C[i]-phi)/s);lim[3]=min(lim[3],(H[i]-phi)/s);lim[4]=min(lim[4],(G[i]-phi)/s)
exact=np.prod(norm.cdf(lim/sig));ind=rng.normal(0,sig,(100000,5));l,h,g=intervals(ind,i);kf=(g&(l<=phi)&(phi<=h)).sum(); print('INDEPENDENT',exact,kf/len(ind),wilson(kf,len(ind)),flush=True);save('mc_independent_check.csv',[[exact,kf/len(ind),*wilson(kf,len(ind))]],'exact,p_mc,ci_low,ci_high')
# Figure maps and distribution, consistent scale for correlations
fig,axs=plt.subplots(1,3,figsize=(9,3.4),layout='constrained',sharex=True,sharey=True)
for j,(ax,corr,q) in enumerate(zip(axs,corrs,maps)):
    im=ax.pcolormesh(a,d,q,vmin=0,vmax=1,cmap='viridis',shading='auto',rasterized=True);ax.contour(a,d,nom.astype(float),[.5],colors='white',linewidths=.8);ax.set(xlabel='HBA descriptor, $a$',title=f'({chr(97+j)}) Correlation {corr:+.1f}',aspect='equal');
    if j==0:ax.set_ylabel('HBD descriptor, $d$')
fig.colorbar(im,ax=axs,label='Pointwise feasibility probability',shrink=.83,pad=.02);figsave(fig,'fig17_mc_reliability')
fig,axs=plt.subplots(1,2,figsize=(8.5,3.65),layout='constrained')
ax=axs[0];ar=np.array(allrows);cols=['#537f9b','#9c8460','#287e75'];
for corr,c in zip(corrs,cols):
    va=np.sort(ar[ar[:,0]==corr,7]*100);ax.step(va,np.arange(1,R+1)/R,where='post',color=c,label=f'$r={corr:+.1f}$')
ax.axvline(nom.mean()*100,ls=':',color='black',label='Nominal');ax.set(xlabel='Feasible grid fraction (%)',ylabel='Cumulative probability',title='(a) Whole-landscape uncertainty');ax.legend(fontsize=9,frameon=False);ax.grid(alpha=.18)
ax=axs[1];xx=np.arange(3);ax.errorbar(xx,summary[:,1],yerr=[summary[:,1]-summary[:,2],summary[:,3]-summary[:,1]],fmt='o',color='#287e75',capsize=3,label='Any feasible node');ax.plot(xx,summary[:,11],'s--',color='#537f9b',label='Best pointwise probability');ax.plot(xx,summary[:,9],'^:',color='#9c8460',label='Multiple grid components');ax.set(xticks=xx,xticklabels=[f'{r:+.1f}' for r in corrs],ylim=(-.03,1.04),xlabel='Inter-family error correlation',ylabel='Probability',title='(b) Existence versus local robustness');ax.legend(fontsize=9,frameon=False,loc='best');ax.grid(alpha=.18);figsave(fig,'fig18_mc_landscape')
