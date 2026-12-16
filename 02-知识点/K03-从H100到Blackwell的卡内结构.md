# K03 从H100到Blackwell，沿一块权重读懂13种配置

假设要比较两台各装八张H200的服务器。每张卡都显示141GB，跑同一个八卡作业，一台却要把一部分通信交给其他链路。先把机箱里的连接画出来，再决定要不要查算子。

把英伟达的[H200规格表](https://www.nvidia.com/en-us/data-center/h200/)和[H200 NVL整机博客](https://developer.nvidia.com/blog/deploying-nvidia-h200-nvl-at-scale-with-new-enterprise-reference-architecture/)摆在一起，先看产品名末尾的SXM和NVL。一张卡有多少本地显存，在规格表里就能找到。一个请求跨到下一张卡要经过什么，得去看服务器的接线。

本课编号接[智算卡对照](../智算卡对照.html)的第14至26项。下图只画一次矩阵计算会遇到的部件，省去控制和返回路径。每张图附近都有原始资料，读图时分清整颗芯片、产品启用的部分和整机。

## 14 H100 SXM

先打开[Hopper架构博客图3和图4](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。图3从整颗GH100俯视，图4放大一个流式多处理器（SM）。图3旁边列了两组数。完整设计有72个纹理处理集群（TPC），每个有2个SM。80GB的H100 SXM5配置启用66个TPC，计132个SM。按每个SM有4个第四代Tensor Core算，这款是528个。若照着完整图数，会多算48个。

```text
主机发出任务
  ↓
GPU把线程块分派到SM
  ├─ 线程束调度器 → 普通运算、地址计算
  └─ 矩阵指令 → Tensor Core → 累加结果
          ↑
   SM内共享内存和寄存器
          ↑
     片上L2缓存 50 MB
          ↑
   10个512位控制器 ↔ 5组HBM3堆栈，共80 GB
```

图里的存储控制器接在显存这一侧。对照[H100产品表](https://www.nvidia.com/en-us/data-center/h100/)，3.35TB/s对应这一侧的标称带宽。900GB/s对应GPU间NVLink的规格。一次推理先在本卡用权重做投影，之后可能要跨卡合并结果，两段数据经过不同的部件。

再翻到架构博客图15和图16。假设程序要反复搬运二维小块，行与行之间隔着整张权重矩阵的宽度。A100已经支持异步复制，线程仍要参与计算各自的地址。Hopper的张量内存加速器（TMA）可根据预先准备好的描述符和起点完成多维复制。少了逐项计算地址的工作，其他线程可以继续算上一块。新块没有到齐之前，消费它的线程仍要等完成信号。

## 15 H100 NVL

把[H100 NVL产品简报的图1、图3](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/h100/PB-11773-001_v01.pdf)和[双卡对照表](https://developer.nvidia.com/blog/deploying-nvidia-h200-nvl-at-scale-with-new-enterprise-reference-architecture/)放在一起。图里横跨两块PCIe卡的是桥，下面各有自己的GPU和显存。产品简报标出了三座桥的安装位置。

```text
主机PCIe插槽                 主机PCIe插槽
     ↕                           ↕
GPU甲 ↔ 本地94 GB HBM3      GPU乙 ↔ 本地94 GB HBM3
  └──────── NVLink桥接 ────────┘
```

两张卡的容量合计188GB。要放一份120GB的权重，普通的单设备分配放不下。若框架把权重均匀切成两份，每卡先放60GB，才有机会给激活和缓存留空间。某层需要另一半结果时还会产生通信，双卡总容量不能说明单条请求会快多少。

**资料核对题。** H200 NVL博客的对照表把H100 NVL显存带宽写成了3.35TB/s。[H100官方型号表](https://www.nvidia.com/en-us/data-center/h100.html)和[联想对应板卡规格](https://lenovopress.lenovo.com/lp1732-thinksystem-nvidia-h100-pcie-gen5-gpu)都把94GB PCIe NVL列为3.9TB/s。课程按这两张细分到板型的表取数。600GB/s则是另一列的NVLink值，不能再乘三座桥。

## 16 H200 SXM

[HGX参考架构](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components)把每GPU与每节点的容量和带宽分开。H200 SXM在Hopper的计算结构旁配置141GB HBM3e，标称4.8TB/s。读[DGX H100与H200用户手册](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)里的GPU托盘图时，找出GPU模组及中间的NVSwitch。它们承担不同的工作。

```text
每个模组内部     HBM3e ↔ L2 ↔ SM内的共享内存、寄存器与计算单元
一台DGX示例     GPU 0至7 ↔ NVLink ↔ 4颗NVSwitch ↔ 其他GPU
主机和网络侧     CPU、GPU、网卡之间另查PCIe拓扑
```

拿一块已经在本卡显存里的16GB权重，假设每次只读一遍，没有其他读写。按十进制单位，16除以4800得到约3.33毫秒。对照H100 SXM，16除以3350约为4.78毫秒。用未舍入的数相减，两者约差1.44毫秒。若权重在一个批次内被反复利用，一次搬运支持了更多乘加，端到端耗时的差距就要重新测。

[H200推理实验博客](https://developer.nvidia.com/blog/nvidia-h200-tensor-core-gpus-and-nvidia-tensorrt-llm-set-mlperf-llm-inference-records/)还换了一个观察角度。显存增加以后，有些任务可以放下更大的批次。复验时第一轮固定并发比较同一份工作，第二轮才增加并发。若只做第二轮，看见吞吐增长，很难分清是每次读取变快，还是同一次读取多服务了几条请求。

## 17 H200 NVL

先看[产品表的互连与板型两行](https://www.nvidia.com/en-us/data-center/h200/)，再看[参考架构博客图1至图3](https://developer.nvidia.com/blog/deploying-nvidia-h200-nvl-at-scale-with-new-enterprise-reference-architecture/)。NVL用PCIe板卡，可以组成两卡或四卡的NVLink桥接组。图1给了一个双CPU、八GPU、五张网络适配器的设计例子，图2和图3分别标出通信路径。下图只保留两组四卡的边界。

```text
桥接组甲    GPU 0  1  2  3     每卡各有141 GB
桥接组乙    GPU 4  5  6  7     每卡各有141 GB
跨组        另查PCIe交换、网卡和通信库选择的路径
```

四卡合计564GB。产品表按每个GPU列出900GB/s的NVLink带宽，博客表1里的四路连接值不能直接当成单卡带宽。若一份模型恰好能放进一组，先比较组内四卡和跨组四卡，保持输入、权重和并行度不变。只改变设备集合，就能检查这条边界的影响。编号按示意图给出，真机要以拓扑为准。某一对卡没有直连桥，仍可能通过交换设备或主机路径通信。

## 18 H800 PCIe 80GB · ThinkSystem

[联想产品指南图1与第4页](https://lenovopress.lenovo.com/lp1814.pdf#page=4)列出了双槽被动散热的Gen5板卡。80GB这一列是HBM2e，显存带宽2TB/s。沿[Hopper的SM图](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)看，矩阵乘加和地址生成都发生在GPU内部。沿板卡图看，主机通过PCIe 5.0 x16与设备交换数据，支持的NVLink连接另有带宽限制。

一次16GB读取的下界为8毫秒。若每次开始推理才从主机传入这16GB，刚才的除法只覆盖数据到卡以后的读显存阶段。把主机传输、设备计算和跨卡归约各打一个时间点，就能查明哪个环节值得继续优化。

## 19 H800 SXM5 80GB

[英伟达虚拟化支持表](https://docs.nvidia.com/ai-enterprise/release-9/latest/infra-software/vgpu/features/multi-vgpu-support.html)列出SXM5 80GB。[英伟达平台清单第5页](https://docs.nvidia.com/595trd1-trusted-computing-solutions-release-notes.pdf#page=5)另列出HGX H800八GPU系统。看这两份资料，可以确定封装安装形式与平台范围。前一节的2TB/s只对应那张PCIe板卡。这里不据此填写SXM5的HBM带宽或SM数量。

从[同代芯片结构图](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)切到[DeepSeek-V3技术报告第3.1节](https://arxiv.org/html/2412.19437v1)，能看到一个实际集群怎样布置训练通信。每台节点内的八个H800通过NVLink和NVSwitch互连，跨机走InfiniBand。报告给出了集群路径，不能据此推断所有H800服务器都配同样的网卡。

```text
本卡矩阵运算     SM ↔ 本卡显存
同机合并         GPU ↔ NVLink ↔ NVSwitch ↔ GPU
跨机交换         GPU所在节点 ↔ 网卡 ↔ InfiniBand ↔ 对端节点
```

给八个进程换一下分组，哪些数据会离开节点？这是读这张图时最有价值的练习。先标出每个进程所在的主机，再画通信组，不能从进程编号连续推断物理距离。

## 20 H800 NVL 94GB PCIe · ThinkSystem

[同一份OEM表的右列](https://lenovopress.lenovo.com/lp1814.pdf#page=4)换成94GB HBM3、3.9TB/s，PCIe接口仍为Gen5 x16。第2页还给出双卡桥接配件。对照[Hopper博客中SM与显存的分工](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，现在可以把“换一张卡”拆成几项可验证的变化。

|同一份16GB数据|80GB PCIe|94GB NVL|
|---|---|---|
|只读本地显存的理论下界|8.00毫秒|4.10毫秒|
|表中NVLink带宽|400GB/s|400GB/s|
|每卡独占的显存容量|80GB|94GB|

假设应用每次都在等另一张卡把结果送来，只看第一行会大幅高估收益。先把两张卡分到同一个通信组，测同样大小的集合通信，再把计时和一次层内矩阵乘法放在一起看。

## 21 H20 SXM5 96GB

先用[英伟达MIG设备表](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html)核对H20的96GB条目。表中给出Hopper、GH100、计算能力9.0和最多7个实例。沿[GH100完整芯片图](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)认出计算集群、L2和显存控制器，再把视线落到软件能分配的实例上。

一个实例只取得它的配置所允许的资源。最多七份不代表每份都能拿到96除以7那么多显存。要估算一份作业的KV缓存，先读当前实例的可用容量和对应计算资源。物理卡的总量只说明这些实例来自哪一块设备。

[英伟达平台清单](https://docs.nvidia.com/595trd1-trusted-computing-solutions-release-notes.pdf#page=5)中另有H20A 96GB的名称。没有部件号对应关系时，本课不把带A的条目、[第三方对照](https://www.hcit.com.cn/hardware/gpu/h20-141g/)或H100的SM数量当成这张卡的完整规格。

## 22 H20 SXM5 141GB

[同一张产品支持表](https://docs.nvidia.com/ai-enterprise/release-9/latest/infra-software/vgpu/features/multi-vgpu-support.html)分列96GB和141GB。[平台清单](https://docs.nvidia.com/595trd1-trusted-computing-solutions-release-notes.pdf#page=5)给出HGX H20 141GB HBM3e八GPU配置。教学图只画已知的层次，具体启用单元和带宽保留待核。

```text
Hopper计算单元（家族图）↔ 片上缓存 ↔ HBM3e 141 GB（平台清单）
模组外                  ↔ HGX平台上的互连（逐机查连接）
```

[第三方文章](https://www.hcit.com.cn/hardware/gpu/h20-141g/)列出了带宽估值。前述厂商条目没有同时给出这个数，本课的带宽练习不自动填值。容量相同的H200 SXM也不能作替身。

只看容量就能回答一个更窄的问题。假设两种配置都给权重及工作区留80GB，余量分别是16和61GB。按每请求消耗2GB的合成预算，容量上限为8条和30条。并发从8增至30以后，队列等待和每步延迟仍可能一起上升。下一步应该测达标请求数。

## 23 B200 SXM

打开[Blackwell架构页](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)的芯片封装示意和[HGX配置表](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components)的B200列。一个数据中心Blackwell GPU由两片硅裸晶共同工作。NV-HBI在封装内连接它们，标称10TB/s。程序把它们当作一颗GPU使用。八个这样的模组依旧按八颗物理GPU规划作业。

```text
一个数据中心GPU封装
    HBM3e ↔ 裸晶甲 ↔ NV-HBI ↔ 裸晶乙 ↔ HBM3e
封装外的通信
    GPU ↔ 第五代NVLink ↔ 交换设备 ↔ 邻卡
```

图中两侧的HBM3e合计才是一颗GPU的标称容量。读到本侧数据时，无须假定每次访问都穿过封装内互连。

再放大一层。[CUTLASS的SM100说明](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)把新一代矩阵指令写作`tcgen05.mma`。[PTX手册第9.7.18.1节](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-memory)解释了Tensor Memory（TMEM）。这块片上空间能放矩阵运算的累加结果，线程再把结果取出做后续处理。TMEM和Hopper的TMA名字很像。前者回答中间结果放在哪里，后者回答多维数据怎样搬进来。

以HGX B200的180GB、最高8TB/s为例，16GB权重只读一遍的下界是2毫秒。若数据还得经过封装外的NVLink交换，另算传输量。卡内两片裸晶之间的10TB/s无法替邻卡承担这段通信。

## 24 B300 SXM

对照[Blackwell Ultra架构博客图1和图2](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/)。图1标出了两片裸晶、各自的计算集群、L2及封装内互连。图2把SM画到Tensor Core和特殊函数单元（SFU）这一层。具体产品的显存仍按[HGX B300表](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components)取288GB HBM3e、最高8TB/s。

沿着一次注意力计算读[英伟达对比图2和图3](https://developer.nvidia.com/blog/making-softmax-more-efficient-with-nvidia-blackwell-ultra/)。第一轮矩阵乘法算查询与键的分数，随后softmax需要指数运算，第二轮矩阵乘法才用权重合并值向量。特殊函数单元负责其中一部分。如果中间这步很慢，后面的矩阵乘法可能只能等。

Ultra提高了指数运算的吞吐。假设三个阶段不能重叠，原来耗时4、2、4微秒，指数那段即使缩成1微秒，整行也只是从10缩到9微秒。若两段计算有重叠，收益还要从实际时间线找。B300多出来的108GB容量和这个算子变化，影响的是两个不同问题。

## 25 RTX PRO 6000 Server Edition

[服务器版参数表](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/)给出96GB GDDR7、512位接口和1597GB/s。板上还有光线追踪单元、编解码引擎和第五代Tensor Core。把摄像头视频送给多模态模型时，这几类硬件承担的工作可以分开看。

```text
压缩码流 → NVDEC → 显存中的图像帧 → 图像预处理 → 视觉编码器
                    ↑                           ↓
               GDDR7上的缓冲区          送往语言模型的特征
```

假设输入已经是解码后的图像，NVDEC就不会因为模型换得更大而自动忙起来。若解码完成后先把帧拷回CPU，再传给GPU，PCIe上会多出两段流量。排查时把解码、转换和推理分段计时。

[英伟达RTX注意力博客](https://developer.nvidia.com/blog/how-to-optimize-nvfp4-attention-on-nvidia-rtx-blackwell-through-register-recycling/)专门讨论了SM120。作者要重新安排寄存器的使用时机，才能让后续乘法有空间。移植B200的程序时先查计算能力和实际选择的内核，不能因为两边都写Blackwell就照用SM100专属的指令路径。

## 26 RTX PRO 6000 Workstation Edition

打开[RTX Blackwell专业卡白皮书](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf#page=8)。图3给出完整GB202，图4把它拆到图形处理集群（GPC），图5画到SM。回到第13页表1，这款工作站卡实际列出12个GPC、94个TPC、188个SM。每个SM有128个CUDA核心和4个Tensor Core，所以得到24064个CUDA核心、752个Tensor Core。照图3直接数完整设计，会得到192个SM。

[工作站产品简报第3页](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/rtx-pro-6000-blackwell-workstation-edition/workstation-blackwell-rtx-pro-6000-workstation-edition-nvidia-us-3519208-web.pdf#page=3)还有96GB GDDR7、1792GB/s、显示输出和视频引擎。它采用双向贯穿式散热设计。拿同一批图像换到工作站，先确认显示与其他图形程序已经占了多少显存，记录持续运行时的功率和频率，再和服务器版对照。[RTX优化博客](https://developer.nvidia.com/blog/how-to-optimize-nvfp4-attention-on-nvidia-rtx-blackwell-through-register-recycling/)可以用来读同系列的计算路径。

两款同为96GB。仅按16GB读取量复算，工作站版约8.93毫秒，服务器版约10.02毫秒。这个差值不包括解码、调度和矩阵运算，不能拿来给整套服务排名。

## 在两台八卡服务器上验图

先从[八卡盘点课](K03-第一次读八卡服务器.md)取一份只读拓扑。A100和H200分别留表。不要根据名字提前填入NVSwitch数量。

1. 查模组名称、作业可见的设备数和实例模式。先排除八个逻辑设备来自少数几张物理卡的情况。
2. 在拓扑矩阵里圈出两对路线不同的GPU。若八卡呈现同一类连接，就记下这个事实，不必虚构第二组。
3. 按[单卡测量课](K03-测一次显存带宽和矩阵计算.md)测本地读写，按[多卡测量课](K09-测一次多卡通信.md)另测同样消息大小的通信。两台各自复验，保留消息大小、卡数和带宽定义。
4. 若H200本地读取更快，八卡一步却没有明显缩短，沿执行时间线找最后完成的那段归约。只有这段等待确实卡在结果返回之前，改善互连才有机会缩短本次请求。

[回到英伟达选型](K03-英伟达智算卡怎么选.md) · [读一层矩阵的性能上限](K03-用Roofline找性能上限.md)
