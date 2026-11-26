"""Resolution dependence of the five-family robust set. No new chemical data."""
from pathlib import Path
import numpy as np
from scipy.ndimage import label
import csv
p=Path(__file__).parent
from response_map import build_model
rows=[]
for n in (101,201,401,801,1201):
    ns=build_model(n)
    for eps in (-.1,0,.1):
        mask=ns['evaluate'](31,eps=eps); lab,k=label(mask);sizes=np.bincount(lab.ravel())[1:];rows.append((n,eps,int(mask.sum()),mask.mean(),k,int(sizes.max()) if k else 0, int((sizes==1).sum())))
with (p/'data/grid_refinement.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['grid_side','margin_threshold','feasible_nodes','fraction','four_neighbour_components','largest_component_nodes','singleton_components']);w.writerows(rows)
for row in rows:print(row)
