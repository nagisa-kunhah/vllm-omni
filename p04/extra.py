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
out=Path('extra')/mode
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
        disable_log_stats=False,seed=0,enable_prefix_caching=False,max_num_seqs=16,tensor_parallel_size=1,
        compilation_config={'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY','cudagraph_capture_sizes':[1,2,4,8,16]})
print('direct captures',hits,flush=True)
if mode!='base': assert hits>=40
prompts=['Explain how rain forms in the atmosphere.', 'Calculate 56 plus 73.', '写一句描写落日的诗。','What is the capital of Peru?',
         'List three blue objects.', 'Define entropy briefly.', '你好，请介绍一下自己。','Write a Python function to sort an array.',
         'When do cherry blossoms open?', 'Translate hello into French.', 'How do birds migrate?', 'Tell me about volcanoes.',
         'What is 42 squared?', 'Describe the sound of wind.', 'Explain photosynthesis.', 'Name a small mammal.']
import hashlib
import platform
import importlib.metadata
from vllm import _version

tokenizer=llm.get_tokenizer()
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
meta=dict(mode=mode,selected=config if mode!='base' else None,captures=hits,
          gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,python=platform.python_version(),
          versions={k:importlib.metadata.version(k) for k in ('flashinfer-python','vllm','triton','torch','transformers','numpy')},
          vllm_commit=_version.__commit_id__,seed=0,checkpoint='openbmb/MiniCPM-o-5_5@360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be',
          sha256={p:digest(p) for p in ('extra.py','direct.py','thinker/config.json',fi.__file__)})
(out/'meta.json').write_text(json.dumps(meta,indent=2))
def run(texts,n,tag,repeat,stop=False):
    p=SamplingParams(temperature=0,max_tokens=n,ignore_eos=not stop,seed=0)
    t=time.perf_counter()
    res=llm.generate(texts,p,use_tqdm=False)
    elapsed=time.perf_counter()-t
    batch=[]
    for prompt,r in zip(texts,res):
        g=r.outputs[0]
        m=r.metrics
        batch.append(dict(prompt=prompt,prompt_ids=list(r.prompt_token_ids),text=g.text,ids=list(g.token_ids),
                          ttft=m.first_token_latency if m else None,
                          decode=m.last_token_ts-m.first_token_ts if m else None,
                          finish=g.finish_reason,stop=g.stop_reason))
    with (out/'raw.jsonl').open('a') as f:
        print(json.dumps(dict(tag=tag,repeat=repeat,max_tokens=n,seconds=elapsed,batch=batch),ensure_ascii=False),file=f)
    return batch
for b in (1,2,4,8,16):
    run(prompts[:b],32,'warm',0)
    for j in range(16 if b==1 else 5):
        run([prompts[j]] if b==1 else prompts[:b],32,'batch',j)
    print('batch done',b,flush=True)
for length in (16,128,384):
    context="A careful observer recorded the weather at dawn. "*100
    ids=tokenizer.encode(context,add_special_tokens=False)[:length]
    query=dict(prompt_token_ids=ids)
    run([query],64,'warm',length)
    for j in range(10):
        run([query],64,'length',j)
    print('length done',length,flush=True)
tests=[('56 + 73','129'),('42 squared','1764'),('100 minus 37','63'),('8 times 9','72'),
       ('capital of France','Paris'),('capital of Peru','Lima'),('capital of Japan','Tokyo'),('capital of Italy','Rome'),
       ('largest planet of our solar system','Jupiter'),('chemical symbol for gold','Au'),
       ('chemical formula for water','H2O'),('opposite of north','south')]
for j,(q,a) in enumerate(tests):
    text=tokenizer.apply_chat_template([dict(role='user',content='Give only the short answer without explanation: '+q+'?')],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    run([text],48,'quality',j,True)
(out/'gold.json').write_text(json.dumps(tests))
print('extra done',flush=True)
