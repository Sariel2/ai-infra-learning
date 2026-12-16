# NCCL怎样选通道和网卡

假设把16个进程排成一个环。A机用八张A100，编号0到7，H机用八张H200，编号8到15。rank 7接下来要把数据交给rank 8。7号进程一定从7号网卡出去吗？对端在H机上排第一，就一定从0号网卡接收吗？

先把这两个猜测写在纸上。读完这节课，你会知道该找哪几份证据，才能填出这条边实际用的两块网卡。要是只拿到一份`nvidia-smi topo -m`，请先把答案留空。

## 先把进程、卡、端口分开

rank是进程在某个通信组里的编号。这里用一进程一卡。假如启动器给H机第一个进程只开放物理卡5，它在进程里可能只看得见`cuda:0`。它在全局组里是rank 8，进到一个只有H机参加的子组里还可能叫rank 0。驱动按PCI位置识别设备，交换机又按实际接线识别端口。这几个数字没有相等的义务。

先用[整机原图与设备核对](../07-GPU服务器整机架构/03-从整机原图找到GPU最近的网卡.md)里的方法定位每个进程。给两台机器各留八行。每行先填通信组、组内rank、主机内编号、作业所见CUDA序号和对应的物理GPU，再把可用网卡、端口和线缆去向填在后面。同一GPU可能有几条出路。哪条在用，要按通道和收发方向另记。

![双路CPU下的八张GPU与四块网卡](https://developer-blogs.nvidia.com/wp-content/uploads/2022/02/high-bandwidth-NVLink-connections.png)

英伟达NCCL技术博客原图 · 双路CPU下的八张GPU与四块网卡　[看原图](https://developer-blogs.nvidia.com/wp-content/uploads/2022/02/high-bandwidth-NVLink-connections.png) · [出处](https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/)

先遮住绿色连线，只看紫色PCIe。图上有四块橙色网卡，每侧CPU下有两个PCIe交换芯片，GPU编号却有八个。再把绿色线放回来，GPU之间又多出可以绕开部分PCIe路径的连接。最上方灰线标了QPI。这是较早平台的教学图，不能据此推断八卡A100或H200的网卡数量和连法。

## 初始化时，先找哪些设备能搭配

把NCCL看成帮一组进程安排数据交换的库。它必须先回答三个实际问题。哪些GPU能彼此直接访问？哪些网卡能直接读写这块显存？选了某条路以后，别的通道还剩多少可用带宽？

沿着公开源码看一遍。这里把版本固定为NCCL v2.27.7-1，用函数名定位，方便对照自己的安装版本。下表按问题分组，实际初始化可能重复计算或裁剪拓扑。

|要查的事|源码入口|读到什么才算有收获|
|---|---|---|
|程序眼中的这台机器长什么样|[topo.cc](https://github.com/NVIDIA/nccl/blob/v2.27.7-1/src/graph/topo.cc)的`ncclTopoGetSystem`|查它如何把系统发现的信息、网络设备和拓扑描述组织成设备及连接。容器里的可见范围会影响结果|
|两点之间有哪些限制|[paths.cc](https://github.com/NVIDIA/nccl/blob/v2.27.7-1/src/graph/paths.cc)的`ncclTopoComputePaths`|找到GPU对等访问及显存直传检查，区分物理上连得通、软件允许和需要中转|
|用哪些边组成环或树|[search.cc](https://github.com/NVIDIA/nccl/blob/v2.27.7-1/src/graph/search.cc)的`ncclTopoCompute`|看搜索如何尝试不同通道数、链路带宽与路径限制。两条边共用一个上行时，不能分别都按独占上行来安排|
|这次从谁的网卡出去|同一文件的`ncclTopoGetNetDev`|普通图路径下，查看通道索引、两端网络设备和中转rank。注意它还有无通信图等分支|

这里得到的是通信库能看到的连接关系。它未必知道机房内某个交换端口此刻积了多少包。即使同一份初始化结果重复使用，网络上的其他作业也能改变这一步的耗时。

## 为什么远一点的网卡有时更合适

![同编号网卡接到同一台叶交换机的两个八卡节点](https://developer-blogs.nvidia.com/wp-content/uploads/2022/02/rail-optimized-network-topology.png)

英伟达NCCL技术博客图1 · 同编号网卡接到同一台叶交换机的两个八卡节点　[看原图](https://developer-blogs.nvidia.com/wp-content/uploads/2022/02/rail-optimized-network-topology.png) · [出处](https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/)

图中左右各有八张GPU。先找左边NIC0和右边NIC0，两条线都到L0。再试左边NIC0到右边NIC3，右侧落到L3，按图示布线就得借上方某个S交换机转接。图中只展开了部分上行，别凭空补齐底部四块网卡的接线。

像这样把不同节点某一组端口接到同一组交换设备，便于让流量沿对应的网络平面走。NCCL文档把这类路径称作rail。两端口名字相同只是一条线索，必须核对布线。再想想开头那条边。如果H侧接收GPU更靠近通往L0的端口，而A侧发送GPU更靠近通往L3的端口，可以比较三种代价。

1. 各用本地较近的端口。在这幅图上，流量需要经过上层交换机，可能与其他作业争用出口。
2. 在A机内先经NVLink把数据交给更靠近L0的另一块GPU，再从它附近的网卡发。这样可能省去一段跨平面流量，也多了一次机内搬运和协调。回看[PXN原图与完整路径](04-从A100显存到H200显存的64MiB.md)。
3. 如果实际两机的端口都接到同一台无额外跨平面代价的交换机，第二条路的好处可能消失。还得问哪条PCIe上行更忙。

[官方环境变量说明](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-cross-nic)中，`NCCL_CROSS_NIC`约束同一个环或树跨节点时怎样配对网络设备。0倾向严格保持对应平面，通信组成员不对称等情形仍需看实际图。1允许使用不同网卡。2尽量对应，另有更合适的路径时允许跨平面。它不指定某台交换机的出端口，也不会替两台主机接好第二条线。

## 两个通道为什么未必带来两倍速度

一个通道可以理解为一套独立推进分块传输的安排。环形通道里，每个rank知道自己的前驱和后继。多个通道能按不同次序搬同一次集合操作的不同部分。通信库还要决定每块交给多少线程、切成多细以及怎样让下一块跟上。通道、物理网口、RDMA队列对和交换机路径之间都没有固定的一一对应关系。

沿用[单环例题](10-Ring怎样把十六份梯度合成一份.md)，每方向过机箱边界120MiB。现在假设两个通道平分64MiB，每个通道的环仍各只有一条A到H的边。每个通道每方向传60MiB。先只看A到H。

|出口条件|需要在最忙资源上发送多少|只按线速的时间下限|
|---|---|---|
|两通道共用一个200Gb/s出口|120MiB|5.033毫秒|
|两个独立200Gb/s出口，后续全程也独立|每个60MiB|2.517毫秒|
|起点分开，最后汇入同一个200Gb/s出口|汇合后120MiB|5.033毫秒|

两张网卡的发送计数都增加，只能排除第一种假设中的单一发送端口。排除第三种还得看交换网络和接收侧。就算第二种成立，额外的通信线程块也可能与反向计算争用GPU执行资源。训练要比较整步时间。

## 提交一个桶以后，为什么有时用环，有时用树

![消息逐渐变大时AllReduce的归一化带宽曲线](https://developer-blogs.nvidia.com/wp-content/uploads/2025/07/nccl-s-curve-plot-1.png)

英伟达NCCL调优文章原图 · 消息逐渐变大时AllReduce的归一化带宽曲线　[看原图](https://developer-blogs.nvidia.com/wp-content/uploads/2025/07/nccl-s-curve-plot-1.png) · [出处](https://developer.nvidia.com/blog/understanding-nccl-tuning-to-accelerate-gpu-to-gpu-communication/)

横轴每一步消息大小翻倍。靠左端，启动、同步和传递小块的时间占比很高。走到中间，同一笔启动开销可以分给更多数据。右端逐渐变平，链路、GPU或其他资源开始限制吞吐。纵轴是BusBW，读法见[K17算例](../../02-知识点/K17-GPUDirect与集合通信.md)。曲线上的转折本身不能证明发生了算法切换，也不能用它预测这两台机器的数值。

- **算法**决定数据依赖关系。Ring逐块沿环推进，Tree分支归约再分发。有些系统还能用其他算法，受设备、操作和软件支持限制。
- **协议**规定相邻参与者如何组织分块、表示数据已就绪。Simple、LL和LL128用于权衡搬运效率与同步等待。它们和网卡使用InfiniBand还是RoCEv2是两个层次。
- **通道数**影响能够同时推进的工作量，也影响所占的GPU资源。

在[tuning.cc](https://github.com/NVIDIA/nccl/blob/v2.27.7-1/src/graph/tuning.cc)里找`ncclTopoGetAlgoTime`。把公式简化成“延迟项加上传输量除以有效带宽”。例如假想两种方案分别要20微秒加每GB用50毫秒、70微秒加每GB用25毫秒。传1MB时分别需要70和95微秒，传8MB时变为420和270微秒。这是十进制单位的手算。真正的模型还会按拓扑、操作和管线等修正，插件可以影响选择。继续读[enqueue.cc](https://github.com/NVIDIA/nccl/blob/v2.27.7-1/src/enqueue.cc)的`getAlgoInfo`，找出哪一步把消息大小以及可用能力带进选择过程。

## 在两台八卡机器上，哪份证据能回答开头的问题

先记录任务使用的NCCL版本、网络插件和通信组。若已有获准的短测试，可仅给这次测试的各进程附加下面两项日志设置。不要改全局配置。详细日志可能包含设备地址与拓扑，只留在实验环境。

```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET,TUNING
```

先看INIT与GRAPH，找通道里的参与者次序。接着对照两边NET连接记录，区分网络后端、具体设备、方向和是否经中转。针对这里锁定版本的常规调度路径，在`enqueue.cc`中搜索`channel{Lo..Hi}`，可以看到由通信组rank 0记录本次操作大小、算法、协议和通道范围的代码。实现分支、版本和日志输出都有差异。若只拿到初始化时列出的多个环和树，保留“本次使用哪个尚未确认”。

最后把发送侧设备和接收侧设备分别还原到现场端口，看同一测试窗口的发送、接收增量及沿途端口的竞争。写下“哪一个桶、哪一个通道、哪一对rank、哪两块端口”，再检查能否逐项给出依据。即使四项都齐了，要判断交换机中间选了哪根上行，仍需现场转发或计数证据。

**自测。** 日志里有八个通道，只有一个端口在传，能直接判为配置错误吗？先查这个通信组可见的网卡、桶的实际通道范围和通道到网卡的映射。多个通道共用同一出口完全可能。只有把另外的可用路径、正确性和整步时间一并比较，才知道有没有必要改。
