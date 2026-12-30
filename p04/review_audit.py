from pathlib import Path
import json
import numpy as np
mismatches=0
for j in range(8):
    dirs=[Path('audit')/m for m in ('base','direct')]
    a,b=[json.loads((p/f'text{j}.json').read_text()) for p in dirs]
    x,y=[np.load(p/f'scores{j}.npz') for p in dirs]
    assert a['forced']==a['ids']==b['forced'] and a['prompt']==b['prompt']
    assert np.all(x['values'][:,0]==x['target'])
    loss=y['values'][:,0]-y['target']
    mismatches+=int((loss>0).sum())
    idx=next((k for k in range(32) if a['ids'][k]!=b['ids'][k]),None)
    print(j, 'first different token', None if idx is None else idx+1, 'score gap',None if idx is None else (x['values'][idx,0]-x['values'][idx,1],loss[idx]),'strictly lost',int((loss>0).sum()))
print('baseline token below optimized maximum',mismatches,'of 256')
