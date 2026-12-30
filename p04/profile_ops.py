"""Collect an independent kernel breakdown after warmup and configuration selection."""
import ast
import json
import statistics
import torch

from micro import run
results=json.load(open('data/micro.json'))
best=ast.literal_eval(min((k for k in results if k!='base' and results[k]['cos']>0.9999),
                           key=lambda k:statistics.median(results[k]['us'])))
for name,kind in [('base','base'),('direct',best)]:
    with torch.cuda.stream(torch.cuda.Stream()):
        run(kind)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run(kind)
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize()
        prof.export_chrome_trace(f'data/op-{name}.json.gz')
