"""Synthetic five-family test; all coefficients and thresholds are illustrative.
No molecule identities, toxicological thresholds, market prices or real DES predictions.
"""
from pathlib import Path
import csv, math, itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import label
from matplotlib.colors import ListedColormap, BoundaryNorm
P=Path(__file__).parent
plt.rcParams.update({'font.family':['EB Garamond','DejaVu Serif'],'font.size':11,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.labelsize':11,'axes.titlesize':12})
N=401
from response_map import build_model
model=build_model(N)
u, a, d, sh, rho, T, eta, water, price, supply, hazard, bio, hs, pc, te, hu, lo, upC, upE, upH, pstat, estat, static, scale, names, full, evaluate = (model['u'], model['a'], model['d'], model['sh'], model['rho'], model['T'], model['eta'], model['water'], model['price'], model['supply'], model['hazard'], model['bio'], model['hs'], model['pc'], model['te'], model['hu'], model['lo'], model['upC'], model['upE'], model['upH'], model['pstat'], model['estat'], model['static'], model['scale'], model['names'], model['full'], model['evaluate'])
def area(m):return m.mean()
vals={m:area(evaluate(m)) for m in range(32)}
# exact Shapley contribution to loss of accessible grid fraction
shap=[]
for j in range(5):
    s=0
    for m in range(32):
        if m&(1<<j):continue
        k=m.bit_count();s+=math.factorial(k)*math.factorial(4-k)/math.factorial(5)*(vals[m]-vals[m|(1<<j)])
    shap.append(s)
assert abs(sum(shap)-(1-vals[full]))<1e-12
rob=evaluate(full);adapt=evaluate(full,True)
assert np.all(~rob|adapt)
# exact shared-circulation margin for nominal and stressed scenarios: all process
# constraints relaxed with same eps, including only adjustable lower/upper constraints.
# use bisection for full margin (static gates and interval). Negative eps tightening.
L=np.full(sh,-5.);H=np.full(sh,10.)
for _ in range(36):
    mid=(L+H)/2
    # eps is an array; broadcasting to two scenarios
    good=evaluate(full,eps=mid)
    H=np.where(good,mid,H);L=np.where(good,L,mid)
margin=H
U=np.minimum.reduce([upC.min(axis=0),upE.min(axis=0),upH.min(axis=0)])
A=lo.max(axis=0)
exact=np.maximum.reduce([static.max(axis=0),(A-U)/(2*scale),(A-.05)/scale,-U/scale])
assert np.max(np.abs(exact-margin))<1e-8
assert np.all(np.abs(margin[(margin<=0)!=rob])<1e-7)
# phase diagram: vary minimum required biodegradation and price ceiling, all else same
# static env and techno gates replaced, other margins unchanged.
prices=np.linspace(2,5,101);bios=np.linspace(.35,.85,101)
# compute base excluding two variable gates but preserve respective other conditions
base=(pc<=0)&(np.max(pstat,axis=0)<=0)&(supply<=1)&(hu<=0)
# recompute actual max leaching static, independent of biodegradation
Lmax=(.004+.035*(1-a)**2+.016*d)*1.5
base &= (Lmax<=.055)&(lo.max(axis=0)<=np.minimum.reduce([upC.min(axis=0),upE.min(axis=0),upH.min(axis=0),np.full(sh,.05)]))
phase=np.zeros((len(bios),len(prices)))
# 2D histogram cumulative: independent exact empirical count for price <= threshold, bio >= threshold
p0=price[base]; b0=bio[base]
for i,b in enumerate(bios):
    v=np.sort(p0[b0>=b]);phase[i,:]=np.searchsorted(v,prices,side='right')/a.size
assert np.all(np.diff(phase,axis=1)>=-1e-12) and np.all(np.diff(phase,axis=0)<=1e-12)
print('single pass:',[vals[1<<i] for i in range(5)])
print('joint',vals[full],'adapt',area(adapt),'components',label(rob)[1], 'shapley',shap,'leaveout',[vals[full^(1<<i)] for i in range(5)])
print('robust +/- .1',area(evaluate(full,eps=-.1)),area(evaluate(full,eps=.1)))
print('phase range',phase.min(),phase.max(), 'margin min',margin.min())
with open(P/'data/holistic_summary.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['family','individual_pass','leave_one_out_pass','shapley_loss']);w.writerows(zip(names,[vals[1<<i] for i in range(5)],[vals[full^(1<<i)] for i in range(5)],shap));w.writerow(['all',vals[full],area(adapt),'']);w.writerow(['tightened_by_0.1',area(evaluate(full,eps=-.1))]);w.writerow(['relaxed_by_0.1',area(evaluate(full,eps=.1))])
np.savetxt(P/'data/holistic_phase.csv',np.column_stack([np.repeat(bios,len(prices)),np.tile(prices,len(bios)),phase.ravel()]),delimiter=',',header='minimum_biodegradation_fraction,maximum_price_eur_kg,feasible_grid_fraction',comments='')
with open(P/'data/holistic_subsets.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['mask','included_families','feasible_grid_fraction']);w.writerows((m,';'.join(names[i] for i in range(5) if m&(1<<i)),v) for m,v in vals.items())
fig,axs=plt.subplots(2,3,figsize=(9,5.8),layout='constrained',sharex=True,sharey=True)
for j,ax in enumerate(axs.flat):
    z=evaluate(1<<j) if j<5 else rob
    ax.imshow(z,origin='lower',extent=[0,1,0,1],cmap=ListedColormap(['#e9e9e9','#397b82']),vmin=0,vmax=1,interpolation='nearest',aspect='equal'); ax.set_title(f'({chr(97+j)}) '+(names[j] if j<5 else 'Joint feasibility'));ax.text(.03,.04,f'{100*z.mean():.1f}%',transform=ax.transAxes,bbox=dict(fc='white',ec='none',alpha=.9),fontsize=12)
    if j>=3:ax.set_xlabel('HBA descriptor, $a$')
    if j%3==0:ax.set_ylabel('HBD descriptor, $d$')
fig.savefig(P/'figures/fig9_families.png',dpi=300);fig.savefig(P/'figures/fig9_families.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8.7,3.8),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]})
ax=axs[0];im=ax.pcolormesh(prices,bios,100*phase,shading='auto',cmap='viridis');ax.plot(4.1,.56,'wo',mec='black');ax.set(xlabel='Maximum DES price (EUR/kg)',ylabel='Minimum biodegradation fraction',title='(a) Holistic specification diagram');fig.colorbar(im,ax=ax,label='Feasible grid (%)')
ax=axs[1];ax.barh(np.arange(5),100*np.array(shap),color='#397b82');ax.set_yticks(np.arange(5),['Physicochemical','Pollutant','Technoeconomic','Human toxicity','Environmental']);ax.invert_yaxis();ax.set(xlabel='Attributed loss (percentage points)',title='(b) Order-independent exclusion');ax.set_xlim(0,max(shap)*118)
for i,v in enumerate(shap):ax.text(100*v+.4,i,f'{100*v:.1f}',va='center',fontsize=10)
fig.savefig(P/'figures/fig10_holistic.png',dpi=300);fig.savefig(P/'figures/fig10_holistic.pdf');plt.close(fig)
