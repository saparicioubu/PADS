"""Lipschitz certification with exact grid samples, Manhattan metric, L=2."""
from pathlib import Path
import csv
import numpy as np
from scipy.ndimage import label
P=Path(__file__).parent
N=201;u=np.linspace(-1,1,N);a,d=np.meshgrid(u,u);h=2/(N-1);L=2
m=np.maximum(.375-a*d,a*a+d*d-.8)
# min-plus distance transform on a rectangular 4-neighbour graph
# uniform edge length h; one-dimensional passes along each coordinate.
def envelope(seed):
    z=seed.copy()
    for i in range(1,N):z[i,:]=np.minimum(z[i,:],z[i-1,:]+L*h)
    for i in range(N-2,-1,-1):z[i,:]=np.minimum(z[i,:],z[i+1,:]+L*h)
    for i in range(1,N):z[:,i]=np.minimum(z[:,i],z[:,i-1]+L*h)
    for i in range(N-2,-1,-1):z[:,i]=np.minimum(z[:,i],z[:,i+1]+L*h)
    return z
rows=[]
for stride in [20,10,5,2,1]:
    selected=np.zeros_like(m,dtype=bool);selected[::stride,::stride]=True
    for delta in [0.,.01]:
        upper=envelope(np.where(selected,m+delta,np.inf));lower=-envelope(np.where(selected,-m+delta,np.inf));assert np.all(lower<=m+1e-12) and np.all(upper>=m-1e-12)
        row=[stride,selected.sum(),delta,(upper<=0).sum(),(lower<=0).sum(),(m<=0).sum(),lower.min(),upper.min(),np.max(upper-lower)];rows.append(row);print(row)
with open(P/'data/lipschitz_certificate.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['stride','queries','delta','inner_nodes','outer_nodes','true_nodes','min_lower','min_upper','max_width']);w.writerows(rows)
