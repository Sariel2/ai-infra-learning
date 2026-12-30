# AI Infra经典论文精读

第一次读论文，先回答一个问题：为什么翻译长句时，模型需要回头看原文？从第一章开始，先看早期注意力的对齐图，再读[Attention Is All You Need](https://arxiv.org/abs/1706.03762)的图1、图2和公式1。读完能手算一个词，就可以继续。

## 怎么读这28篇

- 第一遍只读标有“首读”的论文。用自己的话说出旧方案卡在哪里，画出一条数据路径。英文题名直达论文页，点PDF查看原图。
- 第二遍补进阶篇。合上论文做每章算例，再看答案。写出优化前后哪一项变小，哪一项可能增加。
- 第三遍按需要读选读篇和源码。抄下实验的基线、任务、硬件与指标，补一句换到自己的负载要重测什么。年份按首发或会议年份列示，近年技术报告作为延伸阅读。

想先搞懂推理服务，读01、03、04、05。想看GPU上的实现，读01、02、07。想理解大模型怎么训练，读01、06、08。以下课时包含导读与练习，阅读全文另计。

## [01 模型基础 · 从翻译对齐到Transformer](K05-论文01-模型基础.md)

翻译“河岸”时，模型怎样知道bank说的是银行还是河岸？（55分钟）

- 2014·选读　[Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
- 2017·首读　[Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- 2021·进阶　[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- 2023·进阶　[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)

## [02 注意力优化 · 从FlashAttention到稀疏注意力](K05-论文02-注意力优化.md)

上下文加倍，能不能既少搬数据，又少算一些位置？（65分钟）

- 2022·首读　[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- 2023·进阶　[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)
- 2024·选读　[FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)
- 2024·进阶　[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)
- 2025·选读　[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)

## [03 推理引擎 · 谁能进下一轮，缓存放在哪里](K08-论文03-推理引擎.md)

两条请求长度差十倍，短请求结束后，空位什么时候能交给别人？（45分钟）

- 2022·首读　[Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
- 2023·首读　[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- 2023·进阶　[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)

## [04 推理架构 · 把首字和续写放到两台机器](K07-论文04-推理架构.md)

预填充挤占解码，拆开后第一和第二个字之间为什么可能停得更久？（45分钟）

- 2023·首读　[Splitwise: Efficient generative LLM inference using phase splitting](https://arxiv.org/abs/2311.18677)
- 2024·进阶　[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)
- 2024·选读　[Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079)

## [05 推理加速 · 小模型起草，大模型怎样验收](K07-论文05-推理加速.md)

小模型猜错了，大模型如何纠正而不改变采样分布？（50分钟）

- 2022·首读　[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- 2024·进阶　[EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077)
- 2024·选读　[EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858)
- 2025·选读　[EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840)

## [06 分布式训练 · 一层放不下和训练状态放不下](K13-论文06-分布式训练.md)

加卡后每张卡为什么仍然存着完整的优化器状态？（45分钟）

- 2019·首读　[Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)
- 2019·首读　[ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- 2021·进阶　[ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning](https://arxiv.org/abs/2104.07857)

## [07 模型量化 · 从舍入误差到低比特矩阵乘](K10-论文07-模型量化.md)

同样把权重压成四位，为什么有的层几乎无损，有的层输出明显跑偏？（45分钟）

- 2022·首读　[SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)
- 2022·进阶　[GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- 2023·进阶　[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)

## [08 MoE · 从单专家路由到跨卡负载](K09-论文08-MoE.md)

每个词只用少量专家，为什么还会出现一张卡忙、其他卡等？（45分钟）

- 2021·首读　[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
- 2024·进阶　[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)
- 2024·进阶　[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

