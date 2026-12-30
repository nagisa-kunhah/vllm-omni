import json,re
import numpy as np
from pathlib import Path
def read(m):
    p=Path('extra')/m
    raw=[json.loads(l) for l in (p/'raw.jsonl').read_text().splitlines()]
    gold=json.loads((p/'gold.json').read_text())
    groups={}
    for r in raw:
        tag=r['tag']
        if tag=='warm':
            continue
        b=r['batch']
        assert all(t['finish'] in ('length','stop') for t in b)
        if tag=='quality':
            a=gold[r['repeat']][1]
            answer=b[0]['text'].strip()
            ok=re.sub(r'[^a-z0-9]','',answer.lower())==a.lower()
            print(m,a,ok,repr(answer[:60]))
            groups.setdefault('quality',[]).append(ok)
            continue
        assert all(len(t['ids'])==r['max_tokens'] for t in b)
        group='B'+str(len(b)) if tag=='batch' else 'L'+str(len(b[0]['prompt_ids']))
        ttft=max(t['ttft'] for t in b)*1e3
        tpot=np.mean([t['decode'] for t in b])*1e3/(r['max_tokens']-1)
        assert ttft>0 and tpot>0
        groups.setdefault(group,[]).append([ttft,tpot,r['seconds']*1e3,len(b)*r['max_tokens']/r['seconds']])
    print(m,'score',sum(groups.pop('quality')))
    return raw,groups
a,b=read('base')
c,d=read('direct')
assert len(a)==len(c)
for x,y in zip(a,c):
    assert [p['prompt_ids'] for p in x['batch']]==[p['prompt_ids'] for p in y['batch']]
for k in b:
    print(k,len(b[k]),'ttft,tpot,e2e,tok/s p50,p95')
    for rows in (b[k],d[k]):
        print(np.round(np.percentile(rows,[50,95],axis=0),3))
    print('TPOT reduction %',round(100*(1-np.median(d[k],axis=0)[1]/np.median(b[k],axis=0)[1]),3))
