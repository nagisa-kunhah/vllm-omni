from trace import kernels
import json,statistics
for m in ('base','direct'):
 k=kernels(m)
 print(m)
 rows=[r for r in map(json.loads,open('reprofile/'+m+'/raw.jsonl')) if r['tag']=='timing']
 print('e2e ttft dec',*[statistics.median(f(r)*1000 for r in rows) for f in [lambda r:r['seconds'],lambda r:r['batch'][0]['ttft'],lambda r:r['batch'][0]['decode']]])
 starts=[i for i,e in enumerate(k) if '_prepare_pos_seq_lens_kernel' in e['name']]
 print(len(starts))
 dec=k[starts[-31]:]
 stream=next(e['args']['stream'] for e in dec if 'topkGating' in e['name'])
 def printgroup(g):
    a=[e for e in dec if g(e)]
    print(len(a),round(sum(e['dur'] for e in a)/31000,4))
 printgroup(lambda e:True)
 printgroup(lambda e:any(n in e['name'] for n in ['gate_up','down_reduce','fused_moe::run_global','MoeFCGemm','BuildExpertMaps','expandInputRows','finalizeMoeRouting']))
 printgroup(lambda e:'gemvx' in e['name'] and e['dur']>300)
 printgroup(lambda e:'nvjet' in e['name'])
 printgroup(lambda e:'128x8x64' in e['name'] and 'nvjet' in e['name'])
 printgroup(lambda e:'topkGating' in e['name'])
 print('all streams us',sum(e['dur'] for e in dec)/31)
 def union(ev):
    end=0;active=0
    for e in ev:
        stop=e['ts']+e['dur']
        active+=max(0,stop-max(end,e['ts']))
        end=max(end,stop)
    return active
 print('prefill union',union(k[:starts[1]])/1000,'decode union per',union(dec)/31000)
 print('decode span',(dec[-1]['ts']+dec[-1]['dur']-dec[0]['ts'])/31000)
 for name in ['gate_up','down_reduce','128x8x64_5_32x8x64_tmaAB_alignCD4_bz','192x8x64','384x8x64']:
    print(name,sum(name in e['name'] for e in dec),sum(e['dur'] for e in dec if name in e['name'])/31000)
 print('lm head',[(e['args']['grid'],e['name'][:90]) for e in dec if e['dur']>300][:1])
