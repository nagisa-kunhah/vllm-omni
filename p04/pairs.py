import numpy as np
import json
from pathlib import Path
root=Path('data')
def load(m,j):
    return np.load(root/m/f'logits{j}.npy')
records=[]
for j in range(8):
    a,b=load('base',j),load('direct',j)
    for i,(u,v) in enumerate(zip(a,b)):
        ix=sorted(set(np.argsort(u)[-5:].tolist()+np.argsort(v)[-5:].tolist()+[248102,248103]))
        records.append(dict(prompt=j,step=i,token_ids=ix,base=u[ix].tolist(),direct=v[ix].tolist(),
                            max_abs=float(np.abs(u-v).max()),mae=float(np.abs(u-v).mean()),
                            cosine=float(np.dot(u,v)/np.linalg.norm(u)/np.linalg.norm(v))))
(root/'pairs.json').write_text(json.dumps(records,indent=1))
