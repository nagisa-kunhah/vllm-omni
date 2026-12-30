# MiniCPM-o 5.5 小批量解码实测

单张 RTX PRO 6000 Blackwell Workstation Edition，vLLM 0.36.0，PyTorch 2.14.0+cu132，BF16，TP=1。使用 openbmb/MiniCPM-o-5_5 的 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be 版本，提取 llm.* 权重，去掉键名前缀，以 Qwen3_5MoeForCausalLM 加载。测试只覆盖文本 Thinker。未执行语音、视觉或全双工流水线。

## 解码时延

同一组英文降雨问题，只改变问题编号。贪心解码，忽略 EOS，最大序列长度 512，计时关闭前缀缓存。每档交替生成 1 和 32 个 token，共四对。去掉第一对预热，取其余三对 (T32 − T1) / 31 的中位数，单位为每请求每输出 token 的毫秒数。计时不含 profiler。两种模式均未使用 torch.compile。

| Batch | Eager ms | FULL_DECODE_ONLY ms | 加速倍数 |
|---:|---:|---:|---:|
|1|93.59|5.06|18.51×|
|2|105.56|6.90|15.29×|
|4|106.49|8.17|13.04×|
|8|106.36|8.43|12.61×|
|16|103.67|7.88|13.16×|

同机先测 eager，再测 FULL_DECODE_ONLY。后者启用解码 CUDA Graph 及默认 JIT 预热，日志报告图占用 0.08 GiB。两轮全部 4092 个输出 token ID 一致，包括预热。该对照说明本次 eager 执行存在明显调度开销。不能将该倍数归为 MoE kernel 自身优化或线上服务加速。未更改 kernel，未验证 logits 或全双工轮次决策。后续若做 P04，建议以启用图的模式作对照，优先测专家矩阵计算，并增加不同内容的输入。

## GPU 时间与专家负载

| Batch | 路由与映射 ms | 专家计算 ms | 搬运与合并 ms | 全部 kernel ms | 三项合计占比 | 每层每步活跃专家均值 | 分派总数 |
|---:|---:|---:|---:|---:|---:|---:|---:|
|1|0.245|1.514|0.196|4.991|39.2%|8.00|2240|
|2|0.266|2.206|0.209|6.404|41.9%|9.68|4480|
|4|0.273|3.108|0.226|7.289|49.5%|15.70|8960|
|8|0.272|3.256|0.246|7.591|49.7%|16.30|17920|
|16|0.272|2.553|0.249|7.117|43.2%|11.19|35840|

每档单独采集 eager 模式 8 个输出 token 的 torch trace，按 GPU generation 注释筛选 7 步解码，排除 prefill。逐 kernel 累加时间再除以 7，重叠 kernel 分别计入。占比的分母是全部解码 kernel 的累计时间，不能直接解释端到端时延。40 层均使用 FlashInferExperts。以下每种 kernel 每档均出现 280 次。

- 路由与映射包括 topkGating 和 fusedBuildExpertMapsSortFirstTokenKernel。
- 专家计算包括 fused_moe::run_global 和 MoeFCGemm。
- 搬运与合并包括 expandInputRowsKernel 和 finalizeMoeRoutingKernel。

这些分类仅计入能明确识别的路由专家 kernel，门控线性投影、共享专家及其最终加法只计入分母。专家计算占三项合计约 77%–86%。路由数据单独复跑，因 vLLM 接口要求开启前缀缓存，每档前清空缓存。31 个请求逐一核对，8 个输出 token 均与对应 trace 一致。counts-B*.npy 的维度为 7 步 × 40 层 × 256 个专家，每层每步共 8 × batch 次分派。B=16 的 16 个请求前 8 个输出 token 完全相同，专家重叠度很高。不同文本的负载分布可能明显不同，不能据此推断增大 batch 会降低专家耗时。

## 核验

在解包目录执行 python3 analyze.py、python3 check.py、python3 compare.py。使用 Python 3 和 NumPy。results/profile-B*.json 按文件名对应 results/traces 中的原始 trace。baseline.sha256 包含从远端计算的 46 项校验和。graph 目录有 5 档对照数据。采集脚本的路径以远程 /workspace 为根目录。
