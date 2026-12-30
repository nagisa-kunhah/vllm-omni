"""Compare full decode graphs, using identical greedy prompts and separate fixed-history logits probes."""
import os,sys,json,time,ast,statistics
from pathlib import Path
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
import numpy as np
import torch
from vllm import LLM, SamplingParams
from vllm.model_executor.layers.fused_moe.experts import flashinfer_cutlass_moe as fi
from direct import direct,eligible

mode=sys.argv[1]
out=Path("data")/mode
out.mkdir(exist_ok=True)
orig=fi.flashinfer_cutlass_fused_moe
hits=0
if mode!="base":
    micro=json.load(open("data/micro.json"))
    config=ast.literal_eval(min((k for k in micro if k!='base' and micro[k]['cos']>0.9999),
                                 key=lambda k:statistics.median(micro[k]['us'])))
    print("config",config,flush=True)
    def dispatch(**kw):
        global hits
        if kw['input'].shape[0]==1 and hits==0:
            print("candidate",[(k,(v.shape,v.dtype,v.stride()) if isinstance(v,torch.Tensor) else str(v)[:60]) for k,v in kw.items()],flush=True)
        if not eligible(kw):
            return orig(**kw)
        hits+=1
        return direct(kw['input'],kw['fc1_expert_weights'],kw['fc2_expert_weights'],
                      kw['token_selected_experts'],kw['token_final_scales'],kw['output'],*config)
    fi.flashinfer_cutlass_fused_moe=dispatch

llm=LLM(model='/workspace/thinker',trust_remote_code=True,dtype='bfloat16',max_model_len=512,
        enable_prefix_caching=False,max_num_seqs=16,tensor_parallel_size=1,
        compilation_config={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','cudagraph_capture_sizes':[1,2,4,8,16]})
print('direct captures',hits,flush=True)
if mode!='base': assert hits>=40
prompts=['Explain how rain forms in the atmosphere.', 'Calculate 56 plus 73.', '写一句描写落日的诗。','What is the capital of Peru?',
         'List three blue objects.', 'Define entropy briefly.', '你好，请介绍一下自己。','Write a Python function to sort an array.',
         'When do cherry blossoms open?', 'Translate hello into French.', 'How do birds migrate?', 'Tell me about volcanoes.',
         'What is 42 squared?', 'Describe the sound of wind.', 'Explain photosynthesis.', 'Name a small mammal.']
def gen(p,n):
    return [list(x.outputs[0].token_ids) for x in llm.generate(p,SamplingParams(temperature=0,max_tokens=n,ignore_eos=True),use_tqdm=False)]
for b in (1,2,4,8,16):
    rows=[]
    for j in range(9 if b==1 else 5):
        p=[prompts[j%8]] if b==1 else prompts[:b]
        for n in (1,32):
            start=time.perf_counter()
            ids=gen(p,n)
            rows.append([time.perf_counter()-start,ids])
    (out/f'B{b}.json').write_text(json.dumps(rows))
    print("completed",b,flush=True)
tokenizer=llm.get_tokenizer()
controls=[tokenizer.convert_tokens_to_ids(f'<|{s}|>') for s in ('listen','speak')]
assert len(set(controls))==2 and None not in controls
(out/'controls.json').write_text(json.dumps(controls))
# Logits are collected outside timed calls. Force identical next tokens in both modes.
from vllm.models.qwen3_5.nvidia.model import Qwen3_5MoeForCausalLM as Model
original=Model.compute_logits
logits=[]
def capture(self,*args,**kwargs):
    y=original(self,*args,**kwargs)
    logits.append(y[0].detach().float().cpu().numpy().copy())
    z=torch.full_like(y,-float('inf'))
    z[:,forced[len(logits)-1]]=0
    return z
Model.compute_logits=capture
for j,p in enumerate(prompts[:8]):
    forced=json.load(open("data/base/B1.json"))[2*j+1][1][0][:8]
    logits.clear()
    assert gen([p],8)==[forced] and len(logits)==8
    np.save(out/f'logits{j}.npy',np.stack(logits))
print("probes done",flush=True)
# Text unit protocol. Inject the slot as a single decode step after the user unit.
slot=tokenizer.convert_tokens_to_ids('<ai_spoken_slot>')
assert slot==248159
turns=[]
for p in prompts+['I want to ask you about','Could you please','I was thinking that','Let me finish,',
                  '我还没说完，','请稍等一下。','What would happen if','回答我刚才的问题。']:
    forced=[slot,controls[0]]
    logits.clear()
    assert gen(['<unit>'+p],2)==[forced] and len(logits)==2
    pair=logits[1][controls]
    turns.append({'text':p,'pair':pair.tolist(),'speak':bool(pair[1]>pair[0])})
(out/'turns.json').write_text(json.dumps(turns,ensure_ascii=False))
print("slots done",flush=True)
