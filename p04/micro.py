"""Replay 16 disjoint sets of eight experts to avoid timing an L2-resident layer."""
import json
import torch
from flashinfer.fused_moe import cutlass_fused_moe
from direct import direct

torch.manual_seed(27)
device="cuda"
def rand(*shape):
    return torch.randn(*shape,device=device,dtype=torch.bfloat16)*0.025
w1=rand(256,1024,2048)
w2=rand(256,2048,512)
ids=torch.randperm(256,device=device,dtype=torch.int32)[:128].reshape(16,1,8)
scales=torch.randn(16,1,8,device=device).softmax(-1)
x=rand(16,1,2048)*40
out=torch.empty_like(x)
def run(kind):
    for i in range(16):
        if kind=='base':
            cutlass_fused_moe(x[i],ids[i],scales[i],w1,w2,torch.bfloat16,[],output=out[i])
        else:
            direct(x[i],w1,w2,ids[i],scales[i],out[i],*kind)
if __name__ == "__main__":
    result={}
    with torch.cuda.stream(torch.cuda.Stream()):
        for kind in ['base',(1,1),(2,1),(2,2),(4,2),(4,4),(8,4)]:
            run(kind)
            if kind=='base':
                gold=out.clone()
            diff=(out.float()-gold.float()).abs()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run(kind)
            for i in range(5): g.replay()
            times=[]
            for trial in range(7):
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(20): g.replay()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b)*1000/320)
            result[str(kind)]={"us":times,"max_error":diff.max().item(),"cos":torch.nn.functional.cosine_similarity(out.float(),gold.float(),dim=-1).min().item()}
            print(kind,result[str(kind)],flush=True)
            json.dump(result,open("data/micro.json","w"))
