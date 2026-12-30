"""Collect routing separately so copying expert IDs cannot affect timing."""
from pathlib import Path
import numpy as np
from vllm import LLM, SamplingParams

out = Path("/workspace/results/routes")
out.mkdir(parents=True, exist_ok=True)
llm = LLM(model="/workspace/thinker", trust_remote_code=True, dtype="bfloat16",
          tensor_parallel_size=1, enforce_eager=True, max_model_len=512,
          enable_prefix_caching=True, max_num_seqs=16, enable_return_routed_experts=True)
for batch in (1, 2, 4, 8, 16):
    llm.reset_prefix_cache()
    prompts = [f"Question {i}: Explain how rain forms in the atmosphere." for i in range(batch)]
    outputs = llm.generate(prompts, SamplingParams(max_tokens=8, temperature=0, ignore_eos=True), use_tqdm=False)
    for i, r in enumerate(outputs):
        ids = r.outputs[0].routed_experts
        np.savez_compressed(out/f"B{batch}-request{i}.npz", experts=np.asarray(ids, dtype=np.int32),
                            prompt=r.prompt_token_ids, generated=r.outputs[0].token_ids)
