"""Run text-only Thinker decode and capture the worker's torch profiler trace."""
import json
import time
from pathlib import Path
from vllm import LLM, SamplingParams

out = Path("/workspace/results")
out.mkdir(exist_ok=True)
llm = LLM(model="/workspace/thinker", trust_remote_code=True, dtype="bfloat16",
          tensor_parallel_size=1, enforce_eager=True, max_model_len=512,
          enable_prefix_caching=False, max_num_seqs=16,
          profiler_config={"profiler":"torch", "torch_profiler_dir":str(out/"traces")})
for batch in (1, 2, 4, 8, 16):
    prompts = [f"Question {i}: Explain how rain forms in the atmosphere." for i in range(batch)]
    rows = []
    for length in (1, 32, 1, 32, 1, 32, 1, 32):
        params = SamplingParams(max_tokens=length, temperature=0, ignore_eos=True)
        start = time.perf_counter()
        result = llm.generate(prompts, params, use_tqdm=False)
        rows.append(dict(tokens=length, seconds=time.perf_counter()-start,
                         ids=[list(r.outputs[0].token_ids) for r in result], lengths=[len(r.outputs[0].token_ids) for r in result]))
    (out/f"timing-B{batch}.json").write_text(json.dumps(rows))
    before = set((out/"traces").rglob("*.json*"))
    llm.start_profile()
    traced = llm.generate(prompts, SamplingParams(max_tokens=8, temperature=0, ignore_eos=True), use_tqdm=False)
    llm.stop_profile()
    files = set((out/"traces").rglob("*.json*"))-before
    (out/f"profile-B{batch}.json").write_text(json.dumps(dict(files=[str(f) for f in files],ids=[list(r.outputs[0].token_ids) for r in traced])))
    print("completed",batch,files,flush=True)
