from pathlib import Path
import gzip,json,collections,statistics
root=Path("results")
for b in (1,2,4,8,16):
    f=Path(json.loads((root/f'profile-B{b}.json').read_text())['files'][0])
    t=json.load(gzip.open(root/'traces'/f.name))['traceEvents']
    ranges=[(e['ts'],e['ts']+e['dur']) for e in t if e.get('cat')=='gpu_user_annotation' and e['name'].startswith("execute_context_0(0)_generation_") and not e['name'].endswith('_0(0)')]
    print(b,len(ranges),flush=True)
    ks=sorted([e for e in t if e.get('cat')=='kernel' and any(a<=e['ts']<z for a,z in ranges)],key=lambda e:e['ts'])
    del t
    assert len([e for e in ks if "topkGating" in e["name"]])==280
    for tag in ("BuildExpertMaps","expandInputRows","finalizeMoeRouting","fused_moe::run_global","MoeFCGemm"):
        assert sum(tag in e["name"] for e in ks)==280
    counter=collections.Counter()
    for e in ks:counter[e['name']]+=e['dur']
    groups={'routing':['topkGating','BuildExpertMaps'],'move':['expandInputRows','finalizeMoeRouting'],'compute':['fused_moe::run_global','MoeFCGemm']}
    result={g:sum(v for k,v in counter.items() if any(n in k for n in names))/7000 for g,names in groups.items()}
    result['total']=sum(counter.values())/7000
    result['moe_pct']=100*sum(result[g] for g in groups)/result['total']
    print(result,[(n,sum(n in e['name'] for e in ks)) for names in groups.values() for n in names],flush=True)
    (root/f'kernels-B{b}.json').write_text(json.dumps(dict(ms_per_step=result,kernel_us=counter),indent=2))
