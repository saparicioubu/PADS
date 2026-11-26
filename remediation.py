from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import csv
P=Path(__file__).parent
plt.rcParams.update({'font.family':['EB Garamond','DejaVu Serif'],'font.size':11,'axes.labelsize':11,'axes.titlesize':12,'mathtext.fontset':'stix','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
# All numbers are hypothetical, not fitted or measured.
rho=900.; R=.9; target=.95; f=.002; L=.02; PNEC=.1; C0=.04; Cmax=.12; H0=.015; Hmax=.08; cR=.01; hR=.005; hS=3.; phie=.05; Lmax=.05
m0=L/1000
# dissolved component plus droplet mass; f includes entrained fraction

def caps(price, alpha):
    price,alpha=np.broadcast_arrays(price,alpha)
    C=(Cmax-C0-price*m0)/(rho*(cR+price*f))
    H=np.full_like(price,(Hmax-H0-hS*m0)/(rho*(hR+hS*f)),dtype=float)
    T=(PNEC-L)/(1000*rho*alpha)
    # dissolved constituent limit is a separate gate satisfied here
    return np.stack([C,H,T,np.full_like(C,phie)])

def critical(price,alpha):
    c=caps(price,alpha); p=np.min(c,axis=0)
    return target/(R*(1-target)*p),np.argmin(c,axis=0),p
prices=np.linspace(.5,8,401); D=np.geomspace(500,30000,400)
X,Y=np.meshgrid(prices,D)
fig,axs=plt.subplots(1,2,figsize=(8.6,3.65),layout='constrained',sharey=True)
colors=['#c1c1c1','#ad815a','#608ba7','#70a58c']; cmap=ListedColormap(colors); norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
for ax,alpha,tag in zip(axs,[1e-5,5e-5],['(a) Lower carryover','(b) Higher carryover']):
    dmin,which,phi=critical(prices,alpha)
    # infeasible regions tagged by tightest upper bound; equipment nonbinding here
    code=np.where(Y>=dmin[None,:],3,which[None,:]); assert not np.any(which==3)
    ax.pcolormesh(prices,D,code,shading='auto',cmap=cmap,norm=norm,rasterized=True)
    ax.plot(prices,dmin,'k-',lw=1.4);ax.set_yscale('log');ax.set(xlabel='DES purchase price (EUR/kg)',title=tag,ylim=(500,30000));ax.text(.05,.95,rf'$\alpha={alpha:.0e}$',transform=ax.transAxes,ha='left',va='top',fontsize=10,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=2));ax.plot(2,4000,'o',mfc='white',mec='black',ms=6)
axs[0].set_ylabel('Worst-case distribution ratio, $D$')
fig.legend(handles=[Patch(facecolor=colors[3],label='Feasible'),Patch(facecolor=colors[0],label='Cost limited'),Patch(facecolor=colors[1],label='Climate limited'),Patch(facecolor=colors[2],label='Toxicity limited')],loc='outside lower center',ncol=4,frameon=False,fontsize=10)
fig.savefig(P/'figures/fig8_remediation.pdf',bbox_inches='tight');fig.savefig(P/'figures/fig8_remediation.png',dpi=300,bbox_inches='tight');plt.close(fig)
rows=[]
for a in [1e-5,5e-5]:
 for p in [1.,2.,4.,8.]:
    dc,idx,ph=critical(p,a); bounds=caps(p,a); req=target/(R*(1-target)*4000)
    # independent dense grid checks and exact boundary residual checks
    grid=np.linspace(0,phie,200001); good=(grid<=bounds.min()) & (R*4000*grid/(1+R*4000*grid)>=target)
    assert bool(good.any()) == bool(req<=ph)
    assert abs(R*dc*ph/(1+R*dc*ph)-target)<1e-12
    rows.append([a,p,*bounds,ph,dc,['cost','climate','toxicity','equipment'][idx],req<=ph])
with open(P/'data/remediation_boundary.csv','w',newline='') as out:
 w=csv.writer(out);w.writerow(['entrained_volume_fraction','price_EUR_kg','phi_cost','phi_climate','phi_toxicity','phi_equipment','phi_max','D_min','limiting_constraint','D4000_feasible']);w.writerows(rows)
for row in rows:print(row)
