# 复核路径

在新建的空 /workspace 中解压到独立目录，使用 vllm/vllm-openai 的 vLLM 0.36.0 环境。实测 GPU、版本、代码与权重配置指纹见 extra/{base,direct}/meta.json。复跑时仅复制 Python 文件、index.json 和 reproduce.sh 到干净的 /workspace，运行 bash reproduce.sh。不要在原始证据目录内运行采集脚本，extra.py 会追加记录。

仅查看结果时解压后运行 python3 summarize.py、python3 ops.py、python3 review_audit.py。两侧实测文本、输入及输出 ID、首 token 秒数、解码秒数、整批用时和终止原因见 extra/{base,direct}/raw.jsonl。data/op-*.json.gz 是独立 GPU profiler 记录，data/micro.json 是 CUDA Event 计时。data/{base,direct}/turns.json 是听说判断的逐例分数。audit/ 保存第一轮生成序列和固定历史下 32 步的候选分数。

完整词表分数总计约 121 MiB，保存在原机 /workspace/data 及本地 p04/data。便携包用 data/pairs.json 提供每个位置双方前五候选的并集、听说分数及全词表误差摘要。运行 verify.py 和 pairs.py 需要完整的 logits*.npy。verified.sha256 列出远端原文件指纹，含未随便携包上传的大数组。
