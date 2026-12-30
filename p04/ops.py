import gzip,json,collections
for mode in ('base','direct'):
    events=json.load(gzip.open(f'data/op-{mode}.json.gz'))['traceEvents']
    by_name=collections.defaultdict(list)
    for e in events:
        if e.get('cat')=='kernel':
            by_name[e['name']].append(e['dur'])
    print(mode,sum(map(sum,by_name.values()))/160)
    for k,v in by_name.items():
        print(k[:89],len(v),sum(v)/160)
