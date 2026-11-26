"""Equal-query comparison on four synthetic margin oracles, not real DES.
Ground truth labels are used only for assessment, never to guide a search.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.ndimage import label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from response_map import build_model
from types import SimpleNamespace
h=SimpleNamespace(**build_model(401))
# Bisection oracle for the numerical benchmark.
L=np.full(h.sh,-5.); H=np.full(h.sh,10.)
for _ in range(36):
    mid=(L+H)/2
    good=h.evaluate(h.full,eps=mid)
    H=np.where(good,mid,H); L=np.where(good,L,mid)
h.margin=H
P=Path(__file__).parent
N=201; budget=600; seeds=60
u=np.linspace(-1,1,N);a,d=np.meshgrid(u,u)
cases={'Two broad regions':np.maximum(.15-a*d,a*a+d*d-.8),'Two narrow regions':np.maximum(.375-a*d,a*a+d*d-.8),'Five-family nominal':h.margin[::2,::2],'Five-family tightened':h.margin[::2,::2]+.1}
# Four-neighbour labels; use actual discrete connectivity, including singletons.
methods=['Random','Annealing','Differential evolution','Restart graph descent']

def run(margin,method,seed):
    rng=np.random.default_rng(seed); history=[]
    def query(p):
        p=np.clip(np.rint(p),0,N-1).astype(int);v=margin[p[1],p[0]];history.append((p[0],p[1],v));return p,v
    def random():return rng.integers(0,N,2)
    if method=='Random':
        for _ in range(budget): query(random())
    elif method=='Annealing':
        p,v=query(random())
        for k in range(1,budget):
            # Standard Metropolis descent, geometrically decreasing temperature and proposal width.
            f=k/(budget-1); temp=.2*(.005/.2)**f; scale=20*(1/20)**f
            q,w=query(p+rng.normal(0,scale,2))
            if w<=v or rng.random()<np.exp(min(0,(v-w)/temp)):p,v=q,w
    elif method=='Differential evolution':
        n=20; pop=np.array([random() for _ in range(n)]);v=np.array([query(p)[1] for p in pop])
        while len(history)<budget:
            old=pop.copy();oldv=v.copy()
            for i in range(n):
                if len(history)>=budget:break
                r,s,t=rng.choice(np.delete(np.arange(n),i),3,replace=False)
                mutant=old[r]+.7*(old[s]-old[t]);mask=rng.random(2)<.9;mask[rng.integers(2)]=True
                q,w=query(np.where(mask,mutant,old[i]))
                if w<=oldv[i]:pop[i]=q;v[i]=w
    else:
        # Fixed 8-neighbour pattern, progressively smaller steps. Restart after local minimum.
        moves=np.array([(i,j) for i in [-1,0,1] for j in [-1,0,1] if i or j]);steps=[32,16,8,4,2,1]
        while len(history)<budget:
            p,v=query(random()); k=0
            while k<len(steps) and len(history)<budget:
                bestp,bestv=p,v
                for move in moves[rng.permutation(8)]:
                    if len(history)>=budget:break
                    q,w=query(p+steps[k]*move)
                    if w<bestv-1e-14:bestp,bestv=q,w
                if bestv<v-1e-14:p,v=bestp,bestv
                else:k+=1
    assert len(history)==budget
    return np.asarray(history)

rows=[]; summaries=[]
for ci,(name,margin) in enumerate(cases.items()):
    labs,ncomp=label(margin<=0); print('case',name, 'fraction',np.mean(margin<=0), 'components',ncomp, 'sizes',np.bincount(labs.ravel())[1:])
    for method in methods:
        rr=[]
        for rep in range(seeds):
            hist=run(margin,method,251125+rep); x=hist[:,0].astype(int);y=hist[:,1].astype(int);v=hist[:,2];found=labs[y,x];valid=np.flatnonzero(found>0)
            hits=len(set(found)-{0});first=int(valid[0]+1) if len(valid) else budget+1;unique=len(set(zip(x[valid],y[valid])))
            rec=[name,method,rep,hits/ncomp,int(hits>0),int(hits==ncomp),first,unique,v.min()];rows.append(rec);rr.append(rec[3:])
        z=np.array(rr);n=seeds; phat=z[:,1].mean(); crit=1.96; mid=(phat+crit**2/(2*n))/(1+crit**2/n); half=crit*np.sqrt(phat*(1-phat)/n+crit**2/(4*n*n))/(1+crit**2/n)
        summaries.append([name,method,ncomp,np.mean(margin<=0),phat,mid-half,mid+half,z[:,0].mean(),z[:,2].mean(),np.median(z[:,3]),np.median(z[:,4]),np.median(z[:,5])]);print(method,summaries[-1][4:])
with open(P/'data/search_runs.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['case','method','replicate','component_recall','any_feasible','all_components','first_hit_or_601','unique_feasible','best_margin']);w.writerows(rows)
with open(P/'data/search_summary.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['case','method','components','grid_fraction','hit_rate','wilson_low','wilson_high','mean_component_recall','all_components_rate','median_censored_first_hit','median_unique_feasible','median_best_margin']);w.writerows(summaries)
plt.rcParams.update({'font.family':['EB Garamond','DejaVu Serif'],'font.size':11,'axes.titlesize':13,'axes.labelsize':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
fig,axs=plt.subplots(1,2,figsize=(9,4.1),layout='constrained',sharey=True)
colors=['#b5b5b5','#b69064','#628da8','#387b72']; yy=np.arange(4);width=.18
for k,method in enumerate(methods):
    z=np.array([r[4:] for r in summaries if r[1]==method],float);pos=yy+(k-1.5)*width
    axs[0].barh(pos,z[:,0]*100,height=width*.9,color=colors[k],label=method)
    axs[0].errorbar(z[:,0]*100,pos,xerr=np.maximum(0,np.vstack([(z[:,0]-z[:,1])*100,(z[:,2]-z[:,0])*100])),fmt='none',ecolor='#333333',capsize=2,lw=.6)
    axs[1].barh(pos,z[:,3]*100,height=width*.9,color=colors[k])
for ax in axs:ax.set_xlim(0,105);ax.set_xticks([0,25,50,75,100]);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
axs[0].set_yticks(yy,list(cases));axs[0].invert_yaxis();axs[0].set(xlabel='Runs with a feasible point (%)',title='(a) Discovery success');axs[1].set(xlabel='Mean component recall (%)',title='(b) Functional family coverage')
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False,fontsize=10)
fig.savefig(P/'figures/fig15_benchmark.pdf');fig.savefig(P/'figures/fig15_benchmark.png',dpi=300);plt.close(fig)
