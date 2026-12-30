"""Compute paired errors for matched token histories, plus unforced generation agreement."""
import json,sys,statistics
from pathlib import Path
import numpy as np
root=Path("data")
modes=["base",sys.argv[1] if len(sys.argv)>1 else "direct"]
def read(mode,name):
    return json.loads((root/mode/name).read_text())
for k,v in json.loads((root/'micro.json').read_text()).items():
    print(k,'us',statistics.median(v['us']),v['cos'],v['max_error'])
for b in (1,2,4,8,16):
    times=[]
    generations=[]
    for m in modes:
        a=read(m,f'B{b}.json')
        assert len(a)==(18 if b==1 else 10)
        for i,(_,g) in enumerate(a):
            assert len(g)==b and all(len(t)==(32 if i%2 else 1) for t in g)
        ms=np.array([(a[i+1][0]-a[i][0])*1000/31 for i in range(2,len(a),2)])
        assert (ms>0).all()
        times.append(np.median(ms))
        generations.append(np.array([e[1] for e in a[3::2]]))
    print(b,times,'speedup',times[0]/times[1],'gen differences',np.sum(generations[0]!=generations[1]),'of',generations[0].size)
listen,speak=read('base','controls.json')
assert read(modes[1],'controls.json')==[listen,speak] and listen!=speak
print('listen/speak ids',listen,speak)
x,y=[np.stack([np.load(root/m/f'logits{j}.npy') for j in range(8)]) for m in modes]
assert x.shape==y.shape and x.shape[:2]==(8,8)
assert np.isfinite(x).all() and np.isfinite(y).all()
delta=np.abs(x-y)
cos=(x*y).sum(-1)/(np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1))
print('shape',x.shape,'mean/max abs',delta.mean(),delta.max(),'min cosine',cos.min())
print('argmax differences',np.sum(x.argmax(-1)!=y.argmax(-1)))
for a,c in ((x,y),(x[:,1:],y[:,1:])):
    dec=[t[...,speak]>t[...,listen] for t in (a,c)]
    print('speak totals',*[d.sum() for d in dec],'decision mismatches',np.sum(dec[0]!=dec[1]),'of',dec[0].size)
u,v=[read(m,'turns.json') for m in modes]
assert len(u)==len(v)==24
assert [q['text'] for q in u]==[q['text'] for q in v]
for q in u+v:
    assert np.isfinite(q['pair']).all() and q['speak']==(q['pair'][1]>q['pair'][0])
print('slot speak totals',sum(q['speak'] for q in u),sum(q['speak'] for q in v),'mismatches',sum(a['speak']!=b['speak'] for a,b in zip(u,v)))
