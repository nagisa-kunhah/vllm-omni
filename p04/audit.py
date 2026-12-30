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
out=Path("audit")/mode
out.mkdir(parents=True,exist_ok=True)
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
tokenizer=llm.get_tokenizer()
controls=[tokenizer.convert_tokens_to_ids(f'<|{s}|>') for s in ('listen','speak')]
assert len(set(controls))==2 and None not in controls
(out/'controls.json').write_text(json.dumps(controls))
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
baseline=json.load(open('data/base/B1.json'))
observed=json.load(open(f'data/{mode}/B1.json'))
for j in range(8):
    p=prompts[(j+1)%8]
    forced=baseline[2*j+3][1][0]
    ids=observed[2*j+3][1][0]
    logits.clear()
    assert gen([p],32)==[forced] and len(logits)==32
    a=np.stack(logits)
    assert np.isfinite(a).all()
    ix=np.argsort(a,axis=-1)[:,-5:][:,::-1]
    np.savez_compressed(out/f'scores{j}.npz',top=ix,values=np.take_along_axis(a,ix,axis=1),
                        target=a[np.arange(32),forced],control=a[:,controls])
    (out/f'text{j}.json').write_text(json.dumps(dict(prompt=p,text=tokenizer.decode(ids),ids=ids,
                                                    forced=forced),ensure_ascii=False))
print('audit done',flush=True)
