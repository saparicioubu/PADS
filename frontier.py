"""Three theoretical extensions: stochastic phase diagram, goal-oriented information,
and extinction normal forms. No chemical library or calibrated physical predictions."""
from pathlib import Path
import itertools, math
import numpy as np
from scipy.special import gamma
from scipy.stats import norm
from scipy.integrate import quad
from scipy.ndimage import label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
P=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':['EB Garamond','DejaVu Serif'],'font.size':12,'mathtext.fontset':'dejavusans','axes.labelsize':12,'axes.titlesize':13,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
def save(n,ar,h): np.savetxt(P/'data'/n,ar,delimiter=',',header=h,comments='')
def figsave(f,n):
    for ext in ('pdf','png'): f.savefig(P/'figures'/f'{n}.{ext}',dpi=300)
    plt.close(f)
# 1. Reuse the declared five-family map; uniform tightening theta adds to each family bias.
from response_map import build_model
ns=build_model(81)
sta=ns['static']; A=ns['lo'].max(axis=0); C=ns['upC'].min(axis=0); H=ns['upH'].min(axis=0); G=ns['upE'].min(axis=0); s=ns['scale']; cap=.05; sh=A.shape; N=A.size
# margin is exact largest common tightening that can be accommodated, with sign reversed.
def margin(b):
    aa=A+s*b[1]; u=np.minimum.reduce([C-s*b[2],H-s*b[3],G-s*b[4]])
    return np.maximum.reduce([np.max(sta+b[:,None,None],axis=0),(aa-u)/(2*s),(aa-cap)/s,-u/s])
# Independent explicit interval check, including cases where no interval survives.
rng=np.random.default_rng(2026112501)
for _ in range(200):
    b=rng.normal(0,.15,5); theta=rng.uniform(-.3,.3); bb=b+theta
    explicit=(np.all(sta+bb[:,None,None]<=0,axis=0)&(np.maximum(0,A+s*bb[1])<=np.minimum.reduce([C-s*bb[2],H-s*bb[3],G-s*bb[4],np.full(sh,cap)])))
    assert np.array_equal(explicit,margin(b)+theta<=0)
R=2000; r=.6; sigmas=np.linspace(0,.25,11); thetas=np.linspace(-.28,.28,29); Z=rng.multivariate_normal(np.zeros(5),(1-r)*np.eye(5)+r*np.ones((5,5)),size=R)
rows=[]; ex=np.zeros((len(sigmas),len(thetas))); best=ex.copy(); av=ex.copy(); gap=ex.copy(); classes=ex.copy()
# Simultaneous two-sided Hoeffding band over all grid nodes and existence events at all phase cells.
eps=math.sqrt(math.log(2*(N+1)*len(sigmas)*len(thetas)/.05)/(2*R)); print('phase simultaneous halfwidth',eps,flush=True)
for i,sigma in enumerate(sigmas):
    margins=np.stack([margin(sigma*z).ravel() for z in Z]) if sigma>0 else margin(np.zeros(5)).ravel()[None,:]
    for j,th in enumerate(thetas):
        ok=margins<=-th; pp=ok.mean(axis=0); e=ok.any(axis=1).mean(); q=pp.max(); v=pp.mean(); assert v<=q+1e-12 and q<=e+1e-12
        ex[i,j]=e;best[i,j]=q;av[i,j]=v;gap[i,j]=e-q
        h=eps if sigma else 0.; loe=max(0,e-h); hie=min(1,e+h); loq=max(0,q-h); hiq=min(1,q+h)
        # 0: existence below 0.9; 1: existence >=0.9 but best local reliability below 0.9; 2: reliable node; 3 unresolved.
        c=2 if loq>=.9 else (0 if hie<.9 else (1 if loe>=.9 and hiq<.9 else 3));classes[i,j]=c
        rows.append([sigma,th,e,q,v,e-q,loe,hie,loq,hiq,c])
    print('phase',sigma,flush=True)
save('frontier_phase.csv',rows,'sigma,theta,p_exists,q_max,mean_fraction,gap,exists_lower,exists_upper,qmax_lower,qmax_upper,class')
print('phase ranges',[(k,int((classes==k).sum())) for k in range(4)],'nominal',[(sigmas[i],ex[i,14],best[i,14],av[i,14],classes[i,14]) for i in [0,2,4,6,8,10]],'maxgap',np.max(gap),np.unravel_index(np.argmax(gap),gap.shape),flush=True)
# Independently confirm one preselected gap cell; no tuning on holdout draws.
rng2=np.random.default_rng(2026112503); R2=30000; sg=.1; th=-.02; counts=np.zeros(N,dtype=int); ex2=0
for zz in rng2.multivariate_normal(np.zeros(5),(1-r)*np.eye(5)+r*np.ones((5,5)),size=R2):
    good=margin(sg*zz).ravel()<=-th; counts+=good;ex2+=int(good.any())
q2=counts.max()/R2;e2=ex2/R2; h2=math.sqrt(math.log(2*(N+1)/.05)/(2*R2));print('independent gap',e2,q2,h2,flush=True)
save('frontier_phase_holdout.csv',[[sg,th,R2,e2,q2,h2,e2-h2,q2+h2]],'sigma,theta,draws,p_exists,q_max,halfwidth,exists_lower,qmax_upper')
f,axs=plt.subplots(2,2,figsize=(8.4,6.5),layout='constrained',sharex=True,sharey=True)
for ax,ar,t,cmap in zip(axs.flat,[ex,best,gap,classes],['(a) Existence probability','(b) Best formulation reliability','(c) Existence–reliability gap','(d) Certified regimes'],['viridis','viridis','magma',ListedColormap(['#b5b5b5','#d59b5b','#4b9380','#eee5d5'])]):
    im=ax.pcolormesh(thetas,sigmas,ar,shading='nearest',cmap=cmap,vmin=-.5 if t.startswith('(d)') else 0,vmax=3.5 if t.startswith('(d)') else (1 if not t.startswith('(c)') else max(.1,gap.max())),rasterized=True);ax.set_title(t);ax.axvline(0,c='white' if not t.startswith('(d)') else '0.35',ls=':',lw=.8);cb=f.colorbar(im,ax=ax,shrink=.85)
    if t.startswith('(d)'):
        cb.set_ticks([0,1,2,3],labels=['Existence < 0.9','Gap regime','Reliable node','Unresolved']);ax.plot(th,sg,'*',ms=11,mec='black',mfc='white',zorder=4)
for ax in axs[:,0]:ax.set_ylabel('Family error SD, $\\sigma_b$')
for ax in axs[-1,:]:ax.set_xlabel('Common tightening, $\\theta$')
figsave(f,'fig19_stochastic_phase')
# 2. Exact finite Bayesian assay problem. Nodes in a chain, 5 family biases, binary pass assay with 10% noise.
B=np.array(list(itertools.product([0,1],repeat=5))); p=np.array([.25,.45,.5,.25,.25]);prior=np.prod(np.where(B,p,1-p),axis=1); assert abs(prior.sum()-1)<1e-12
# gate matrix: 1 = node fails if that family is in adverse state, 0 = independent of it.
gates=np.array([[1,0,0,1,0]]*3+[[0,0,1,1,1]]+[[0,1,0,0,1]]*3)
OK=(B@gates.T)==0; starts=OK & ~np.column_stack([np.zeros(len(B),bool),OK[:,:-1]]); ncomp=starts.sum(axis=1); T=np.minimum(ncomp,2); E=(ncomp>0).astype(int)
# measurement Y=1 means adverse; independently flipped with probability eta.
eta=.1; lik=np.where(B,1-eta,eta)
def entropy(pr):
    pr=np.asarray(pr); pr=pr[pr>0];return -np.sum(pr*np.log2(pr))
def probs(w,target): return np.bincount(target,weights=w,minlength=target.max()+1)
def Ht(w,target):return entropy(probs(w,target))
def update(w,j,y):
    v=w*(lik[:,j] if y else 1-lik[:,j]); q=v.sum();return q,v/q

def mi(w,j,target):return Ht(w,target)-sum(q*Ht(v,target) for q,v in [update(w,j,0),update(w,j,1)])
def choose(w,remain,policy):
    if policy=='topology':return max(remain,key=lambda j:mi(w,j,T))
    if policy=='existence':return max(remain,key=lambda j:mi(w,j,E))
    if policy=='local':return max(remain,key=lambda j:entropy([w@lik[:,j],1-w@lik[:,j]]))
    raise ValueError(policy)
def walk(w,remain,policy,depth):
    if depth==0:return np.array([Ht(w,T),Ht(w,E),1-probs(w,T).max(),1-probs(w,E).max()])
    choices=remain if policy=='random' else [choose(w,remain,policy)]
    return sum(sum(q*walk(v,[k for k in remain if k!=j],policy,depth-1) for q,v in [update(w,j,0),update(w,j,1)]) for j in choices)/len(choices)
# Finite-horizon Bayes-optimal entropy, computed by exhaustive decision-tree recursion.
def opt(w,remain,target,depth):
    if depth==0:return Ht(w,target)
    return min(sum(q*opt(v,[k for k in remain if k!=j],target,depth-1) for q,v in [update(w,j,0),update(w,j,1)]) for j in remain)
optimal=np.array([[d,opt(prior,list(range(5)),T,d),opt(prior,list(range(5)),E,d)] for d in range(6)])
print('optimal',optimal,flush=True);save('frontier_information_optimal.csv',optimal,'assays,topology_optimal_entropy,existence_optimal_entropy')
policies=['topology','existence','local','random']; irows=[]; curves={}
print('prior topology',probs(prior,T),'existence',probs(prior,E),flush=True)
for j in range(5): print('MI',j,mi(prior,j,T),mi(prior,j,E),entropy([prior@lik[:,j],1-prior@lik[:,j]]),flush=True)
for ip,policy in enumerate(policies):
    curves[policy]=np.array([walk(prior,list(range(5)),policy,d) for d in range(6)])
    for depth,row in enumerate(curves[policy]):irows.append([ip,depth,*row])
    print('policy',policy,curves[policy],flush=True)
save('frontier_information.csv',irows,'policy_index,assays,topology_entropy,existence_entropy,topology_error,existence_error');save('frontier_information_states.csv',np.column_stack([B,prior,ncomp,OK]),'bP,bA,bC,bH,bE,prior,components,node0,node1,node2,node3,node4,node5,node6');save('frontier_information_mi.csv',[[j,mi(prior,j,T),mi(prior,j,E),entropy([prior@lik[:,j],1-prior@lik[:,j]])] for j in range(5)],'family,MI_topology,MI_existence,assay_entropy')
# All policies converge at full budget: exact check (assay noise is still present).
assert np.max(np.ptp(np.stack([x[-1] for x in curves.values()]),axis=0))<1e-12
f,axs=plt.subplots(1,3,figsize=(9.2,3.5),layout='constrained'); cols=['#267b73','#547a9b','#a77a4a','#777777']; ax=axs[0];x=np.arange(7);ax.plot(x,np.zeros(7),c='.65',lw=2);ax.scatter(x,np.zeros(7),s=115,c=['#6a91b0']*3+['#d0a164']+['#7ea28f']*3,zorder=2,edgecolors='white');ax.set(xlim=(-.6,6.6),ylim=(-.9,.9),title='(a) Seven-node graph');ax.text(1,.32,'Left\nP, H',ha='center');ax.text(3,-.55,'Bridge\nC, H, E',ha='center');ax.text(5,.32,'Right\nA, E',ha='center');ax.axis('off');
for ix,ax in enumerate(axs[1:]):
    for pol,c in zip(policies,cols):ax.plot(np.arange(6),curves[pol][:,ix],marker='o',ms=3,c=c,label={'topology':'Topology MI','existence':'Existence MI','local':'Assay entropy','random':'Random'}[pol]);
    ax.plot(optimal[:,0],optimal[:,ix+1],'k--',lw=.9,label='Bayes-optimal');ax.set(xlabel='Number of assays',ylabel='Expected entropy (bit)',title=['(b) Topology','(c) Existence'][ix],xticks=range(6));ax.grid(alpha=.15)
axs[1].legend(fontsize=9,frameon=False);figsave(f,'fig20_information')
# 3. Extinction scaling: normal forms. Conditional uniform box estimate of true weighted volume;
# multiply by shrinking box Jacobian. Add controlled higher-order term to test asymptotic convergence.
# Normalized measure here is Lebesgue, not the disk reference probability.
rng=np.random.default_rng(2026112502);deltas=np.logspace(-5,-1,9);forms=[('smooth interior',[2,2],[2,2]),('boundary + tangent',[1,2],[1,2]),('quartic degeneracy',[2,4],[2,2]),('two active boundaries',[1,1],[1,1])]; srows=[]
for fi,(name,powers,multip) in enumerate(forms):
    pwr=np.array(powers,float); mult=np.array(multip);k=(1/pwr).sum();coef=np.prod(mult*gamma(1+1/pwr))/gamma(1+k)
    for delta in deltas:
        # unit positive box; signs integrated by symmetry. H=sum |z|^p + 0.4 sum |z|^(p+1), so H>=Q.
        Y=rng.random((400000,2));Zloc=Y*delta**(1/pwr);hit=(np.sum(Zloc**pwr+.4*Zloc**(pwr+1),axis=1)<=delta); vol=np.prod(mult)*delta**k*hit.mean();se=np.prod(mult)*delta**k*np.sqrt(hit.mean()*(1-hit.mean())/len(hit))
        srows.append([fi,delta,k,coef,vol,se,vol/(coef*delta**k)])
    sub=np.array([v for v in srows if v[0]==fi]);print('scaling',name,'k',k,'C',coef,'ratio near',sub[0,-1],'slope small 4',np.polyfit(np.log(sub[:4,1]),np.log(sub[:4,4]),1)[0],flush=True)
save('frontier_scaling.csv',srows,'model,delta,exponent,coefficient,estimated_volume,se,ratio')
# Nonseparable homogeneous quartic; independent polar quadrature and box Monte Carlo.
coupling=[]
for lam in [0.,1.,4.,12.]:
    coef=.5*quad(lambda t:(np.cos(t)**4+np.sin(t)**4+lam*np.cos(t)**2*np.sin(t)**2)**(-.5),0,2*np.pi,epsabs=1e-12)[0]
    Zloc=rng.uniform(-1,1,(1000000,2)); v=Zloc[:,0]**4+Zloc[:,1]**4+lam*Zloc[:,0]**2*Zloc[:,1]**2;h=(v<=1);est=4*h.mean();se=4*np.sqrt(h.mean()*(1-h.mean())/len(h));coupling.append([lam,coef,est,se]);assert abs(coef-est)<5*se
print('coupled quartic',coupling,flush=True);save('frontier_quartic.csv',coupling,'lambda,quadrature,mc,mc_se')
f,axs=plt.subplots(1,2,figsize=(8.4,3.7),layout='constrained');ar=np.array(srows)
for i,(name,_,_) in enumerate(forms):
    aa=ar[ar[:,0]==i];c=['#547a9b','#267b73','#a77a4a','#775f91'][i];axs[0].loglog(aa[:,1],aa[:,4],'o',ms=3,c=c);axs[0].loglog(aa[:,1],aa[:,3]*aa[:,1]**aa[:,2],'-',c=c,label=f'{name} ($\\kappa$={aa[0,2]:g})');axs[1].semilogx(aa[:,1],aa[:,6],'o-',ms=3,c=c)
axs[0].set(xlabel='Slack, $\\delta$',ylabel='Accessible Lebesgue measure',title='(a) Extinction exponents');axs[0].legend(fontsize=9,frameon=False);axs[1].axhline(1,c='.4',ls=':');axs[1].set(xlabel='Slack, $\\delta$',ylabel='Measured / leading-order volume',title='(b) Higher-order corrections');
from matplotlib.ticker import FuncFormatter
for ax in axs:ax.grid(alpha=.18);ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos: f'{v:.0e}'))
axs[0].yaxis.set_major_formatter(FuncFormatter(lambda v,pos: f'{v:.0e}'))
figsave(f,'fig21_extinction')
