"""B=1, TP=EP=1 MiniCPM-o 5.5 BF16 routed expert path for FlashInfer's [up, gate] layout."""
import torch
import triton
import triton.language as tl


@triton.jit
def gate_up(X, W, Ids, Temp, H: tl.constexpr, N: tl.constexpr, ROWS: tl.constexpr):
    route = tl.program_id(1)
    expert = tl.load(Ids + route).to(tl.int64)
    valid = (expert >= 0) & (expert < 256)
    expert = tl.where(valid, expert, 0)
    j = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, H)
    x = tl.load(X + k).to(tl.float32)
    base = W + expert * (2*N*H) + j[:, None]*H + k[None, :]
    up = tl.sum(tl.load(base).to(tl.float32) * x[None, :], 1)
    gate = tl.sum(tl.load(base + N*H).to(tl.float32) * x[None, :], 1)
    tl.store(Temp + route*N + j, up * (gate * tl.sigmoid(gate)))


@triton.jit
def down_reduce(Temp, W, Ids, Scales, Out, H: tl.constexpr, N: tl.constexpr,
                TOP: tl.constexpr, ROWS: tl.constexpr):
    j = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, N)
    acc = tl.full((ROWS,), 0., tl.float32)
    for r in tl.static_range(TOP):
        expert = tl.load(Ids + r).to(tl.int64)
        valid = (expert >= 0) & (expert < 256)
        expert = tl.where(valid, expert, 0)
        x = tl.load(Temp + r*N + k).to(tl.float32)
        w = tl.load(W + expert * (H*N) + j[:, None]*N + k[None, :])
        val = tl.sum(w.to(tl.float32) * x[None, :], 1)
        acc += tl.where(valid, val.to(tl.bfloat16).to(tl.float32) * tl.load(Scales + r).to(tl.float32), 0.)
    tl.store(Out + j, acc)


def direct(x, w1, w2, ids, scales, out, rows=2, down_rows=2):
    h, n = w2.shape[1:]
    top = ids.numel()
    temp = x.new_empty((top, n))
    gate_up[(n//rows, top)](x,w1,ids,temp,h,n,rows,num_warps=4)
    down_reduce[(h//down_rows,)](temp,w2,ids,scales,out,h,n,top,down_rows,num_warps=4)
    return out


def eligible(a):
    x,w1,w2,ids,s,out = [a[k] for k in ('input','fc1_expert_weights','fc2_expert_weights',
                                        'token_selected_experts','token_final_scales','output')]
    return (x.shape==(1,2048) and w1.shape==(256,1024,2048) and w2.shape==(256,2048,512)
            and ids.shape==s.shape==(1,8) and out.shape==x.shape
            and x.dtype==w1.dtype==w2.dtype==out.dtype==torch.bfloat16
            and ids.dtype==torch.int32 and s.dtype==torch.float32
            and all(t.is_contiguous() and t.is_cuda for t in (x,w1,w2,ids,s,out))
            and a.get('tp_size',1)==a.get('ep_size',1)==1
            and not a.get('quant_scales') and all(a.get(k) is None for k in
                ('fc1_expert_biases','fc2_expert_biases','swiglu_limit','swiglu_alpha','swiglu_beta'))
            and getattr(a['activation_type'],'name','').lower()=='swiglu')
