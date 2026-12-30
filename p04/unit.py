import torch
from direct import direct
torch.manual_seed(19)
for h,n,top in [(64,16,2),(128,32,8)]:
    x,w,v=[torch.randn(shape,dtype=torch.bfloat16)*0.1 for shape in [(1,h),(12,2*n,h),(12,h,n)]]
    ids=torch.randperm(12)[:top].int()
    scales=torch.randn(top).softmax(0)
    actual=direct(x,w,v,ids,scales,torch.empty_like(x))
    up,gate=(w[ids].float()@x.float().T).chunk(2,dim=1)
    z=(up*torch.nn.functional.silu(gate)).bfloat16()
    gold=(v[ids].float()@z.float()).bfloat16().squeeze(-1)
    expected=(gold.float()*scales[:,None]).sum(0).bfloat16()
    torch.testing.assert_close(actual[0],expected,atol=0.0001,rtol=0.02)
    print(h,n,top,'passed')
for bad in (-1,256,2**31-1):
    invalid=ids.clone()
    invalid[0]=bad
    actual=direct(x,w,v,invalid,scales,torch.empty_like(x))
    expected=(gold[1:].float()*scales[1:,None]).sum(0).bfloat16()
    torch.testing.assert_close(actual[0],expected,atol=0.0001,rtol=0.02)
    print("masked",bad)
