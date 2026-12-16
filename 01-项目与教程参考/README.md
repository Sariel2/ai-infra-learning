# AI Infra 项目与教程参考

从 R01 的中文课看懂一次生成，再读 R02、R03 对比有无缓存。第一次通读只需看源码和图，先不用租卡。留到实战时，再按 [知识点路线](../02-知识点/README.md) 选 vLLM 或 SGLang，拿相同输入和指标做对照。

**评分按入门 / 工程排列，各 5 分。** 入门看是否解释前提、配图或小例子、能否从熟悉的后端场景起步。工程看实现细节、能否追到代码或复现实验、是否说明适用条件。5 分适合当主教材，4 分可指导一次练习，3 分需对照别的资料，2 分及以下只作线索。评分针对这门课，核对日期为 2026-12-14。

## 先把一个请求讲清楚

- **R01 · 5 / 5**　[Datawhale × RadixArk 中文推理课](https://github.com/datawhalechina/zero-to-sglang) · [教材发布页](https://github.com/datawhalechina/zero-to-sglang/releases/tag/pdf-2026-11-12) · K01～K11。先看第一部分的推理、GPU 与 KV，再跳到第二部分的 HTTP 服务与并发。画出客户端取消后调度器还要回收的资源。第一次遇到矩阵运算时回看 K02。
- **R02 · 5 / 3**　[GitHub · minGPT](https://github.com/karpathy/minGPT) · [模型代码](https://github.com/karpathy/minGPT/blob/37baab71b9abea1b76ab957409a1cc2fbfba8a26/mingpt/model.py) · K02、K04、K05。第 52～66 行可逐步推导注意力矩阵的形状，再到第 283 行看生成循环。找出每次预测如何重新输入上下文，作为理解缓存的起点。
- **R03 · 4 / 4**　[GitHub · llama2.c](https://github.com/karpathy/llama2.c) · [ run.c](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c) · K05、K06、K10。把第 79～87 行的缓存分配和第 255～262 行的写入地址对上。再比较 [量化实现](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/runq.c) 中的分组、缩放因子和矩阵乘。
- **R04 · 4 / 3**　[知乎 · 腾讯技术工程，AI Infra 源码入门](https://zhuanlan.zhihu.com/p/2042276135682192774) · [同日公众号版](https://mp.weixin.qq.com/s/gCRMjGry2EmBmv1CFfCzVQ) · K02、K05、K10。两版合用R04。跟着 Llama 3 的推理过程检查张量维度，思考为何分块注意力可以减少显存读写。

## 再看多请求如何共用显存

- **R05 · 5 / 4**　[vLLM 博客 · PagedAttention](https://vllm.ai/blog/2023-06-20-vllm) · K06、K08。用分页动画理解一条逻辑上连续的序列怎样落在分散的物理块中。再画出并行采样遇到写入时哪些块需要复制。
- **R06 · 4 / 5**　[GitHub · nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) · [调度器](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py) · K07、K08、K12。从等待队列追到运行队列，观察 token 预算不足时如何切分输入、块不足时如何抢占。此处的调度顺序仅适用于这份教学代码。
- **R07 · 3 / 5**　[vLLM 博客 · V1 架构](https://vllm.ai/blog/2025-01-27-v1-alpha-release) · K01、K07～K09。把请求到达、引擎调度、模型执行和流式返回分别放到进程图上。对比 R06，解释统一分配 token 预算能表达哪些工作。这是 2025 年的 Alpha 设计记录。
- **R08 · 4 / 4**　[LMSYS 博客 · RadixAttention](https://www.lmsys.org/blog/2024-01-17-sglang/) · K06、K08。以多轮对话为例，画出共享前缀、分叉节点和可淘汰叶子。再区分节省 KV 存储和省下重复前向计算这两种收益。
- **R09 · 3 / 5**　[GitHub · mini-sglang](https://github.com/sgl-project/mini-sglang) · [缓存管理器](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/scheduler/cache.py) · K01、K06～K09、K12。检查前缀查询传入了哪些 token，追到树上匹配、加锁和回收。再查请求取消时谁释放引用。

## 最后审阅性能结论

- **R10 · 3 / 5**　[LMSYS 博客 · Llama 3 服务压测](https://www.lmsys.org/blog/2024-07-25-sglang-llama3/) · K03、K09～K11。记录在线请求速率、端到端延迟中位数和离线输出吞吐各自的分母。留意数据生成勘误和前缀缓存关闭条件，旧版横评只用于学习实验设计。
- **R11 · 2 / 2**　[X · vLLM 谈 kvcached](https://x.com/vllm_project/status/1980776841129701411) · K06、K11、K12。多个模型可利用闲置 KV 容量。先判断哪些内存可回收，再设计同时出现流量峰值的对照实验。短帖没有给出性能承诺。
- **R12 · 4 / 2**　[公众号 · SGLang 中文课程导读](https://mp.weixin.qq.com/s/0q40q3WLGpPv-sjBSFwl2w) · K01、K07～K09。介绍从概念到实现、再到读正式项目的路径。公众号要求验证，按公开转述和课程仓库交叉核对，未存公众号全文。与 R01 指向同一课程，复习时只算一次。

## binnnliu系列，下一篇该从哪里读

腾讯技术工程的六篇文章里，推理入门与前面的R04讲的是同一次推理。先用它认清请求、位置和词表的维度。下面按要解决的问题选读，评分仍按入门、工程排列。

- **R24 · 5 / 4**　[GPU怎样工作](https://mp.weixin.qq.com/s/XS7ZGI9NRoq97Ef8majOuA)。跟着一个CUDA程序看CPU提交工作、线程块分配和线程束执行。读[K03线程课](../02-知识点/K03-线程怎样在SM上执行.md)时，试着指出哪一步需要同组线程交换数据。
- **R25 · 4 / 5**　[模型数学与Infra优化](https://mp.weixin.qq.com/s/V727TpGvRjo5RvYRGZl6oA)。同样沿最后一维求和，RMSNorm处理的是隐藏分量，注意力的softmax处理的是可见位置。到[K10](../02-知识点/K10-一行分数怎样交给GPU.md)把一行分给两组线程。
- **R26 · 3 / 5**　[如何让大模型输出确定的结果](https://mp.weixin.qq.com/s/YRwGxVsO93M0-2bupN-bqQ)。围绕混批引起的算子切换，对照矩阵乘法、归一化和注意力的累加顺序。[K12](../02-知识点/K12-贪心解码为什么还会变.md)用标准库复现分数接近时的选词变化，并核对课程采用的vLLM版本。
- **R27 · 2 / 5**　[深入理解线性注意力](https://mp.weixin.qq.com/s/O0_v8wz4iHxbkDLENy7EPg)。从历史加权和走到残差写入和遗忘门，再看共享前缀与推测解码怎样恢复状态。先做[K06分叉题](../02-知识点/K06-线性注意力怎样记住前文.md)，再读分块递推。
- **R28 · 3 / 5**　[百万上下文难在哪里](https://mp.weixin.qq.com/s/TGCA8sBQ_qIC9ZlO8gD-aQ)。逐项区分每个位置存多少、本轮选多少和跨层能复用什么。先读[K05稀疏注意力](../02-知识点/K05-全注意力与稀疏注意力.md)，再查[模型配置](../04-经典模型分析/百万上下文怎样读配置.md)。两篇进阶文里的Kimi版本不同，按对应模型卡判断。

## 拿着一个问题读正式代码

下列项目均链接到课程使用的版本。打开对应的源文件，按精读课给出的函数名和行号往下找。第一次读调度代码，建议把请求编号写在纸上。等数组顺序变了，还能知道每一行是谁的。

- **R13 · 2 / 5**　[GitHub · vLLM v0.35.0](https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914) · [调度器](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py)。从[K08的抢占推演](../03-经典框架与实战/vLLM/调度源码精读.md)开始。A先入队，GPU却把B放在前面。沿请求ID找回各自的采样结果，再算B这次多做了多少计算。
- **R14 · 2 / 5**　[GitHub · SGLang v1.0.0](https://github.com/sgl-project/sglang/tree/168f85b3a1d85935da845cef2dd7fdd777329db1) · [缓存树](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/mem_cache/radix_cache.py)。和R09对照，先画两页KV，再查一次匹配如何改变能被淘汰的叶子。[K06的缓存实验](../03-经典框架与实战/SGLang/缓存源码精读.md)给出了拆分前后的数字。
- **R15 · 3 / 5**　[GitHub · Triton v3.3.1融合注意力](https://github.com/triton-lang/triton/blob/d654e0f2d91f07496454e0fcbec2a9b97df37d47/python/tutorials/06-fused-attention.py) · [示例](https://github.com/triton-lang/triton/blob/d654e0f2d91f07496454e0fcbec2a9b97df37d47/python/tutorials/06-fused-attention.py)。先手算[K05的四个数](../02-知识点/K05-分块注意力.md)，再对照第114至161行，找出哪两处要乘同一个缩放系数。

## 读完先做一次纸面推演

假设每页装 4 个 token，两条长度均为 9 的请求只共享前 6 个 token。每条请求各需几页？如果只复用完整页，合计几页？为什么后两枚公共 token 没能节省一页？写下推演，再看 [源码对照和答案](源码走读.md)。

源文件链接指向上游固定提交。博客和课程请通过原站阅读。

## 训练、集群与跨机通信

以下五项于2026年12月16日核对，沿用入门与工程各5分的评分方式。先任选一台八卡服务器做纸面推演，再看另一台的条件是否相同。只有两端都具备所需的设备、网络和测试权限，才进入跨机实验。

- **R16 · 3 / 5**　[GitHub · PyTorch的分布式训练](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/nn/parallel/distributed.py#L1681-L1707) · [DDP](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/nn/parallel/distributed.py) · [K13分布式训练](../02-知识点/K13.md)。先读K09的集合通信。假设8个进程各处理4条样本，累积两轮才更新。第一轮的前向和反向都要放进`no_sync`范围，下一轮再同步梯度。示例只有几行，适合查漏掉的同步边界。想判断64条样本是否恰好各见一次，还要读[采样器](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/utils/data/distributed.py)。
- **R17 · 3 / 5**　[GitHub · Hugging Face PEFT的LoRA层](https://github.com/huggingface/peft/blob/3c7b6e7f0252cb18386d86b056a9b100a8160792/src/peft/tuners/lora/layer.py#L142-L195) · [线性层](https://github.com/huggingface/peft/blob/3c7b6e7f0252cb18386d86b056a9b100a8160792/src/peft/tuners/lora/layer.py) · [K14模型微调](../02-知识点/K14.md)。先用K02的形状规则把两块小矩阵相乘。沿默认初始化读到B矩阵全为零，就能说明为什么第一次更新前输出应与基础模型相同。源码还给出了多种初始化和缩放分支，做对照时得先确认实际选项。
- **R18 · 4 / 4**　[GitHub · NVIDIA DCGM Exporter的指标配置](https://github.com/NVIDIA/dcgm-exporter/blob/517dd340bea6a7af9688a0f39992b203aec21bfe/etc/default-counters.csv#L47-L77) · [指标表](https://github.com/NVIDIA/dcgm-exporter/blob/517dd340bea6a7af9688a0f39992b203aec21bfe/etc/default-counters.csv) · [K15 GPU集群管理](../02-知识点/K15.md)。先读K11的监控窗口。第47、53、77行依次给出利用率比例、最近一次Xid编号与显存字节数。读表就能识别单位和计数错误。要查某个时段哪份作业占卡，还需同一时段的分配记录。
- **R19 · 2 / 5**　[GitHub · Kubernetes节点资源筛选](https://github.com/kubernetes/kubernetes/blob/93248f9ae092f571eb870b7664c534bfc7d00f03/pkg/scheduler/framework/plugins/noderesources/fit.go#L564-L659) · [调度代码](https://github.com/kubernetes/kubernetes/blob/93248f9ae092f571eb870b7664c534bfc7d00f03/pkg/scheduler/framework/plugins/noderesources/fit.go) · [K16 Kubernetes算力调度](../02-知识点/K16.md)。先做K15的可分配卡数题。在整卡设备插件模式下，一台节点余4张卡和6核CPU。申请4张卡和8核时，逐项代入第585行与第647行，先看到CPU不够。这个函数能解释资源余量，污点和队列还要另查。
- **R20 · 4 / 5**　[GitHub · NVIDIA NCCL Tests的带宽推导](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/doc/PERFORMANCE.md#L16-L63) · [推导](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/doc/PERFORMANCE.md) · [K17跨机RDMA通信](../02-知识点/K17.md)。会算K09的传输量后，读[AllReduce实现](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/all_reduce.cu)第59至64行。16个进程的算法带宽为16GB/s时，乘上30/16得到30GB/s。公式能逐行复算，判断哪条网卡传了多少字节仍要对照端口计数。

这五份精读资料的提交号和上游许可见[同步记录](同步记录.md)。

## K13　追一次真实的分片更新

- **R16补读 · PyTorch**　先打开[DDP的归约器](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/csrc/distributed/c10d/reducer.cpp#L1088-L1112)，找出1号桶已经就绪却没有发起通信的条件。再看[分片优化器](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/distributed/optim/zero_redundancy_optimizer.py#L681-L703)怎样按整张量分配。对照[DDP](../02-知识点/K13-DDP怎样同步梯度.md)和[FSDP2](../02-知识点/K13-FSDP怎样收放参数.md)，标出梯度桶与模块参数组各自开始通信的时刻。
- **R21 · 4 / 5**　[GitHub · DeepSpeed v0.20.2](https://github.com/deepspeedai/DeepSpeed/tree/df62f05630635be9288d1291c791e80b555d6c29) · [分片更新](https://github.com/deepspeedai/DeepSpeed/blob/df62f05630635be9288d1291c791e80b555d6c29/deepspeed/runtime/zero/stage_1_and_2.py) · [ZeRO原理](../02-知识点/K13-ZeRO怎样分片.md)。先从第3264至3287行追到更新后的参数交换。再回到第1806至1842行，看为什么设置归约分散后，仍可能看到AllReduce。源码能解释配置与执行路径的差异，但先修要求较高。建议做完[八卡分片小实验](../03-经典框架与实战/八卡训练分片对照.md)再读。

上面两个实现的版本、文件和许可见[同步记录](同步记录.md)。实测按实验环境记版本。

## K14　同一条训练样本，哪些数会被更新

- **R17补读 · PEFT**　先读[量化训练准备](https://github.com/huggingface/peft/blob/3c7b6e7f0252cb18386d86b056a9b100a8160792/src/peft/utils/other.py#L125-L141)，查冻结与精度转换的先后。再看[量化线性层中的低秩分支](https://github.com/huggingface/peft/blob/3c7b6e7f0252cb18386d86b056a9b100a8160792/src/peft/tuners/lora/bnb.py#L481-L536)，对照[LoRA的两步更新](../02-知识点/K14-LoRA怎样改变权重.md)解释第一次前向为什么应保持基座输出。
- **R22 · 5 / 5**　[GitHub · Transformers v4.51.3的因果语言模型损失](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/loss/loss_utils.py#L41-L63) · [损失函数](https://github.com/huggingface/transformers/blob/5f4ecf2d9f867a1255131d2461d75793c0cf1db2/src/transformers/loss/loss_utils.py)。先按[SFT课](../02-知识点/K14-SFT怎样计算损失.md)把第40号工单的标签写在纸上，再追第56行的切片。代码足够短，能对上每一个位置。接着查[全量更新](../02-知识点/K14-全量微调怎样更新模型.md)中的共享词表和各层投影。
- **R23 · 4 / 5**　[GitHub · bitsandbytes 0.45.5](https://github.com/bitsandbytes-foundation/bitsandbytes/tree/d72cb9cb6046ae17a2cec9bd628b860aa4891110) · [代表值与量化实现](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/bitsandbytes/functional.py)。读[QLoRA](../02-知识点/K14-QLoRA怎样用四位权重训练.md)之后，从第1061行核对NF4代表值。再看[第一次前向选择计算类型](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/bitsandbytes/nn/modules.py#L436-L481)，解释为什么请求的精度与层实际选择的精度可能不同。跟到CUDA内核前需要读过矩阵和量化课。

固定修订和许可见[版本清单](同步记录.md)。把三份实现合在一起检查时，先看[八卡微调对照](../03-经典框架与实战/八卡微调方案对照.md)的起点评估，别把加载方式造成的差异算成训练收益。
