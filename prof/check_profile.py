from trace import kernels
from collections import Counter
for mode in ('base','direct'):
 k=kernels(mode)
 starts=[i for i,e in enumerate(k) if '_prepare_pos_seq_lens_kernel' in e['name']]
 assert len(starts)==32
 events=k[starts[1]:]
 print(mode,'last large GEMV followed by sampling',sum('gemvx' in e['name'] and e['args']['grid'][0]==62048 and any('gumbel_sample' in x['name'] for x in events[i:i+6]) for i,e in enumerate(events)))
 group=[e for e in events if '128x8x64_5_32x8x64_tmaAB_alignCD4_bz' in e['name']]
 print('GDN adjacency',sum('128x8x64_5_32x8x64_tmaAB_alignCD4_bz' in e['name'] and any('causal_conv1d_update' in x['name'] for x in events[i:i+4]) for i,e in enumerate(events)),len(group))
