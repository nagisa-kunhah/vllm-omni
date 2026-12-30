import gzip,json,collections
def kernels(mode):
 t=json.load(gzip.open(f"profiles/{mode}.json.gz"))['traceEvents']
 return sorted((e for e in t if e.get('cat')=='kernel'),key=lambda e:e['ts'])
if __name__=='__main__':
 k=kernels('direct')
 print(len(k),k[-1]['ts']-k[0]['ts'])
 c=collections.Counter()
 for e in k:c[e['name']]+=e['dur']
 for n,d in c.most_common(20):print(n[:76],int(d))
 print([(i,e['name'][:42])for i,e in enumerate(k) if 'embedding' in e['name'].lower()][:8])
 print([i for i,e in enumerate(k) if 'gate_up' in e['name']][:3])
