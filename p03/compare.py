from pathlib import Path
import json,statistics
for b in (1,2,4,8,16):
    a,c=[json.loads(Path(folder,f"timing-B{b}.json").read_text()) for folder in ("results","graph")]
    times=[]
    for r in (a,c):
        assert [e['tokens'] for e in r]==[1,32]*4
        assert all(e['lengths']==[e['tokens']]*b for e in r)
        times.append(statistics.median((r[i+1]['seconds']-r[i]['seconds'])*1000/31 for i in (2,4,6)))
    diffs=[sum(x!=y for r,s in zip(a[i]['ids'],c[i]['ids']) for x,y in zip(r,s)) for i in (1,3,5,7)]
    print(b,*times,times[0]/times[1],diffs)
