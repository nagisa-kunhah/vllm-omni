import json,statistics
for b in [1,2,4,8,16]:
    groups=[]
    for m in ['base','batch']:
        rows=[r for r in map(json.loads,open('sweep/'+m+'/raw.jsonl')) if r['tag']=='batch' and len(r['batch'])==b]
        groups.append(rows)
    stats=[(statistics.median(x['seconds']*1e3 for x in r),statistics.median(x['batch'][0]['decode']*1e3/31 for x in r)) for r in groups]
    pairs=[(x,y) for a,c in zip(*groups) for x,y in zip(a['batch'],c['batch'])]
    assert all(x['prompt_ids']==y['prompt_ids'] and len(x['ids'])==len(y['ids'])==32 for x,y in pairs)
    print(b,stats,100*(1-stats[1][0]/stats[0][0]),sum(x['ids']==y['ids'] for x,y in pairs),len(pairs))
