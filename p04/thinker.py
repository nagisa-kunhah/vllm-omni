import json
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
src=Path('/workspace/model')
dst=Path('/workspace/thinker')
dst.mkdir(exist_ok=True)
cfg=json.loads((src/'config.json').read_text())
cfg={k:v for k,v in cfg.items() if k not in ('auto_map','vision_config','audio_config','tts_config','slice_config')}
cfg.update(model_type=cfg['text_model_type'],architectures=['Qwen3_5MoeForCausalLM'])
(dst/'config.json').write_text(json.dumps(cfg,indent=2))
for p in src.iterdir():
    if p.name.startswith(('tokenizer','tokenization_','special_tokens','vocab','merges','chat_template','added_tokens')) and not (dst/p.name).exists():
        (dst/p.name).symlink_to(p)
idx=json.load(open('/workspace/index.json'))['weight_map']
for name in sorted(set(v for k,v in idx.items() if k.startswith('llm.'))):
    keys=[k for k,v in idx.items() if v==name and k.startswith('llm.')]
    if not (dst/name).exists():
        with safe_open(src/name,framework='pt') as f:
            save_file({k[4:]:f.get_tensor(k) for k in keys},dst/(name+'.tmp'),metadata={'format':'pt'})
        (dst/(name+'.tmp')).rename(dst/name)
    print(name,len(keys),flush=True)
