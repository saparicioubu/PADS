"""Coupled five-family synthetic response map and common-operation feasibility."""
import numpy as np

def build_model(N=401):
    """Return response arrays and an interval-feasibility evaluator on an N×N grid."""
    u=np.linspace(0,1,N); a,d=np.meshgrid(u,u); sh=a.shape
    # two scenarios: nominal and stressed feed; fixed composition; surrogate physical units
    # x and y are abstract component descriptors, not molecular structures
    rho=850+260*a-90*d
    T=294-18*d+9*(a-.4)**2
    eta=8+65*(a-.1)**2+25*(1-d)**2
    water=0.015+0.09*(1-a)*d
    price=0.7+3.7*d+0.8*a
    supply=0.45+0.45*d+0.45*a # demand / available supply
    hazard=0.25+1.1*a*d+0.25*(1-d)**2 # fictitious normalized endpoint ratio
    bio=0.95-0.48*a-0.10*d
    hs=1.2+2.3*d+0.6*a
    # normalized fixed gates; positive = failure
    pc=np.maximum.reduce([(T-290)/5,(eta-45)/10,(65-np.abs(rho-998))/20,(water-.07)/.02])
    te=np.maximum((price-4.1)/1,(supply-1)/.2)
    hu=(hazard-1)/.3
    # For each scenario: affine upper circulation bounds and affinity floors.
    # Raw D values depend on complementary descriptors; stress also increases leaching.
    lo=[]; upC=[]; upE=[]; upH=[]; pstat=[]; estat=[]
    for stress in [0,1]:
        D1=10**(3.03+1.55*a+0.45*d-0.22*stress)
        D2=10**(3.18+0.35*a+1.15*d-0.14*stress)
        # 95% molecular removal, regeneration 0.9; illustrative two-solute panel
        low=np.maximum(19/(.9*D1),19/(.9*D2))
        # independent affinity target and capacity of hypothetical contactor
        pstat.append((np.maximum(1800/D1,1800/D2)-1))
        L=(.004+.035*(1-a)**2+.016*d)*(1+.5*stress) # mg/L
        alpha=(.6+2.4*(1-d)+.5*stress)*1e-5
        m0=L/1000; f=.002; cr=.008; hr=.004
        uc=(.12-.035-price*m0)/(rho*(cr+price*f))
        ue=(.08-.012-hs*m0)/(rho*(hr+hs*f))
        ua=(.10-L)/(1000*rho*alpha) # illustrative aquatic concentration ceiling mg/L
        ue=np.minimum(ue,ua)
        # separate human screening exposure proxy; dimensionless dose/reference ratio
        # fixed exposure + slope times phi, all illustrative
        uh=(1-(.15+.25*a+.1*stress))/(45+120*d+25*stress)
        estat.append(np.maximum((L-.055)/.015,(.56-bio)/.15))
        lo.append(low);upC.append(uc);upE.append(ue);upH.append(uh)
    lo=np.array(lo);upC=np.array(upC);upE=np.array(upE);upH=np.array(upH)
    # Group gates on a common decision variable phi. For each subset, if pollutant group
    # absent phi=0 is allowed for this diagnostic only (not a functional treatment).
    # physical group includes equipment cap, other groups introduce process bounds.
    # equipment cap baseline always applied for numerical domain.
    static=np.stack([pc,np.max(pstat,axis=0),te,hu,np.max(estat,axis=0)])
    scale=.005
    names=['Physicochemical','Pollutant','Technoeconomic','Human toxicity','Environmental']
    full=(1<<5)-1

    def evaluate(mask, adaptive=False, eps=0.):
        ids=[i for i in range(5) if mask&(1<<i)]
        sta=np.max(static[ids],axis=0) if ids else np.full(sh,-np.inf)
        # relaxed constraints g<=eps: fixed scale for circulation, all dimensions normalized
        lower=np.maximum(0,lo-eps*scale) if 1 in ids else np.zeros_like(lo)
        upper=np.full_like(lo,.05)
        for i,U in [(2,upC),(3,upH),(4,upE)]:
            if i in ids:upper=np.minimum(upper,U+eps*scale)
        if adaptive: ok=np.all(lower<=upper,axis=0)
        else:ok=lower.max(axis=0)<=upper.min(axis=0)
        return (sta<=eps)&ok

    return locals()
