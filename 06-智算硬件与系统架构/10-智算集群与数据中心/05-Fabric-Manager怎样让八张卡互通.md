# Fabric Manager怎样让八张卡互通

A机和H机都能在管理工具里看到八张GPU。现在有两份启动记录。A机的进程在CUDA初始化时报告系统还没准备好。H机上有一张卡能做单卡计算，却不能用NVLink访问另外七张卡。两个现象能不能都从机内互连的初始化过程找到解释？

先限定题目。A机假定采用HGX A100八卡NVSwitch底板，H机假定采用HGX H200八卡NVSwitch底板，两台都使用裸机上的整卡。这是根据厂商公开资料设计的两份故障练习。实际设备先核对整机型号、底板和连接方式。如果是PCIe板卡或局部桥接，不能凭GPU名字认定一定有NVSwitch，更不能据此断言缺少Fabric Manager服务就是故障。

## 主机为什么要分别找到GPU和交换芯片

![HGX A100底板上八张GPU和六颗NVSwitch的PCIe连接](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/_images/a100-baseboard.png)

英伟达Fabric Manager指南图4 · HGX A100底板上八张GPU和六颗NVSwitch的PCIe连接　[看原图](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/_images/a100-baseboard.png) · [出处](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html)

从图顶的CPU Complex出发，沿黑线向下。左边和中间的两组分支分别接到四张A100。最右边还有一条路，经由PCIe Switch连到NVS 1至NVS 6。即使先把所有绿色的线遮住，主机依然有自己的路径能找到这些设备。

现在只看绿色的线。它们表示另一组连接。0号GPU想访问7号GPU的内存，走NVLink时需要经过交换芯片。这个数据包不需要先交给顶端CPU，再由CPU沿着黑线送下来。图里为便于阅读只画了简化关系。每张卡接到六颗交换芯片的具体方法见[八卡交换网络](../08-PCIe与GPU互连/05-八张卡上的NVSwitch怎样分担流量.md)。

这两种线给了我们一个排查顺序。先问主机是否找齐了要管理的对象，再问这些对象之间的连接有没有准备好。按这张底板图，除了八个GPU，还应核对六个交换设备。若只按厂商名称过滤PCIe清单，数到十四个相关设备完全有可能。它们承担两类不同的工作。

## 一张GPU怎样知道该把包发往哪里

![用户态的Fabric Manager与GPU和NVSwitch驱动的分工](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/_images/nvswitch-stack.png)

英伟达Fabric Manager指南图1 · 用户态的Fabric Manager与GPU和NVSwitch驱动的分工　[看原图](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/_images/nvswitch-stack.png) · [出处](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html)

先找中间那条横向虚线。下方是内核态的GPU和NVSwitch驱动，再下面是硬件。右上角的Fabric Manager通常缩写为FM。左上角是DCGM和NVML。它们可以报告设备状况，右边的FM还要参与配置机内通信网络。左下角的BMC走带外管理路径，读到传感器并不能替代这个配置过程。

用0号访问7号的例子拆开看。

1. **找齐端口。** 系统需要知道哪些GPU端口接到了哪些交换芯片。即使两块板上的GPU数量相同，交换芯片数量和端口对应关系也可能不同。FM启动时还会检查与当前加载的内核驱动栈是否兼容。版本检查在此处失败，后面的任务就缺少了必要的前提。
2. **把链路建立起来。** 连接两端要完成链路训练，确认这条物理通道能正常传输。这里的训练与神经网络训练无关。A100与H200参考平台上的这项工作由不同部件分担。
3. **把目的地与可走的端口联系起来。** 在这里讨论的第二、第三代NVSwitch平台上，FM参与配置交换端口间的路由，并按平台需要设置GPU侧路由和端口映射。这样，送往7号的请求才有相应的转发路径。应用能访问对端的哪段内存，另受CUDA上下文、映射与权限约束。
4. **持续观察连接。** 运行过程中设备或链路可能出错。FM参与错误监测，交换芯片按已经建立的转发关系运送数据。不要把管理进程的CPU使用率当成这次梯度的搬运速度。

可以把这四项当作检查单。它们之间有依赖，实际发生次序和硬件、驱动、服务各自承担的工作还要看平台。

## A机为什么会在第一次CUDA初始化就停住

在DGX A100和HGX A100八卡参考系统上，第二代NVSwitch不具备后面要讲的自主链路初始化能力。内核驱动加载以后，FM要协调驱动初始化和训练GPU到交换芯片的NVLink连接。

假设一次开机记录中，先出现了八个GPU控制器，然后驱动开始工作，平台立即启动了训练容器。FM此时还没有完成整机初始化。容器即使暂时只做一次单卡初始化，也可能得到`cudaErrorSystemNotReady`。英伟达在[裸机初始化说明](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html)中还列出了FM初始化失败这一种原因。

怎样区别两种情况？把同一次开机的服务日志、进程首次初始化时间和后续平台就绪记录摆在一起。若报错先出现，稍后有成功完成的记录，同一环境后续作业也能初始化，启动过早值得排查。若服务反复在版本检查处退出，等再久也没有完成记录，先查服务实际使用的驱动和软件包。单独抄一个报错编号无法完成这项判断。

## H机为什么链路已经亮了，还要等注册

![HGX H100参考底板上的四颗交换芯片和两组PCIe重定时器](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/_images/h100-baseboard.png)

英伟达Fabric Manager指南图5 · HGX H100参考底板上的四颗交换芯片和两组PCIe重定时器　[看原图](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/_images/h100-baseboard.png) · [出处](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html)

注意图上的字样是H100。这里借它来读同代平台的布局。右边只剩NVS 1到NVS 4，左边和中间标着PCIe Retimers。重定时器负责恢复信号时序和质量。右边连交换芯片的PCIe Switch才在分配下行连接。不能把三个蓝色方块都当成相同的交换器。

[英伟达支持平台表](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html)把DGX H200和HGX H200列为第三代NVSwitch系统。手册说明，除另作说明外，H200沿用H100的相关步骤，实际NVLink数量可能因平台而异。实物位置可对照[H100与H200托盘原图](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html#gpu-tray-components)。

在支持自主链路初始化ALI的参考平台上，GPU和NVSwitch硬件自己就能训练NVLink。要通过这些链路对等访问，GPU还必须向交换网络完成注册。可以分两次问。第一，两端能不能通过这根链路交换信号？第二，这张GPU是否已经成为可使用这组互连的成员？注册失败可能让GPU失去NVLink对等访问能力，同时仍可用于不依赖这种对等访问的任务。

假设H机只有7号注册失败，另外七张之间仍可彼此访问。八张卡两两配对，忽略方向共有`8 × 7 ÷ 2 = 28`对。剩余七张有21对，涉及7号的七对全都要单独查。若区分读写发起方向，原先有56条有向关系，受影响的是14条。这个数描述可能受影响的设备对，不等于物理链路断了14根，更不能按14除以56预测训练降速比例。

## 怎样给八卡任务下结论

在由systemd管理FM的裸机上，可按现有权限查看以下记录。若平台由驱动容器管理服务，转看对应组件已有的日志与状态。不要只因主机上查不到同名服务就判失败。

```bash
systemctl status nvidia-fabricmanager --no-pager
journalctl -b -u nvidia-fabricmanager --no-pager -n 80
nvidia-smi -q
nvidia-smi topo -m
nvidia-smi nvlink -s
```

第一步看服务是否运行，再看本次开机是否完成配置。第二步逐卡对照`Fabric`栏、拓扑矩阵和链路状态。旧版输出可能出现`State = In Progress`与`Status = N/A`，表示还在等待握手。手册的成功示例是`Completed`与`Success`。只读状态中的“已结束”还缺结果。部分版本已将这两个字段标为弃用，需按[当前管理工具说明](https://docs.nvidia.com/deploy/nvidia-smi/index.html)检查实际提供的健康摘要、带宽降级、路由恢复及平台记录。字段缺失时，保留未确认。

第三步看任务是否真的用上。矩阵中看得见一条物理路径，与作业实际通过这条路径完成集合通信还隔着设备权限、通信库选择和运行时状态。核对已有的单机正确性、对等访问与集合通信记录，再看[双机训练的选路](../09-智算网络与RDMA/12-NCCL怎样选通道和网卡.md)。若A机自己的八卡集合操作都没通过，暂时没有依据把双机失败归到交换机房的网络。

## 交付练习，先遮住注册记录读矩阵

换一份独立的合成记录，异常设备的编号变了。假设两台机器都已完成单卡加法。训练任务要求每台机器上的八张卡都能通过NVLink两两访问。下面是H机同一次开机、同一批设备的检查结果，行号是发起读取的GPU，列号是数据所在的GPU。

`Y`表示指定路径上的读取成功且结果正确，`N`表示该方向未通过NVLink访问检查，`-`表示自己访问自己，未列入测试。这里已经单独核对路径，其他通路的复制成功不算Y。

```text
    0 1 2 3 4 5 6 7
0   - Y Y Y N Y Y Y
1   Y - Y Y N Y Y Y
2   Y Y - Y N Y Y Y
3   Y Y Y - N Y Y Y
4   N N N N - N N N
5   Y Y Y Y N - Y Y
6   Y Y Y Y N Y - Y
7   Y Y Y Y N Y Y -
```

先写出所有失败方向共有的设备号，再核对下表。同一编号对应同一块物理设备。表内把H机平台记录简化为“成功”“失败”。A机另有整机初始化成功记录及56个方向全部通过的结果。

| H机设备号 | 单卡加法 | 链路训练 | 交换网络注册 |
|---|---|---|---|
| 0 | 通过 | 完成 | 成功 |
| 1 | 通过 | 完成 | 成功 |
| 2 | 通过 | 完成 | 成功 |
| 3 | 通过 | 完成 | 成功 |
| 4 | 通过 | 完成 | 失败 |
| 5 | 通过 | 完成 | 成功 |
| 6 | 通过 | 完成 | 成功 |
| 7 | 通过 | 完成 | 成功 |

**核对结果。** 第4行有七个N，第4列另有七个N，对角线不计。其余42个方向全是Y。失败方向都经过4号，注册记录又恰好指向4号，因此先查这张卡所在路径的注册日志和交换侧事件。单凭矩阵不能断定4号GPU硬件已损坏。若只有第4行失败而第4列全成功，就应保留方向差异，进一步核对由谁发起访问、上下文和对等访问授权。

**给调度方的答复。** 这批记录下，A机通过了本题的机内检查，H机还没有满足八卡条件。保留本次设备映射，等平台记录恢复正常后再核对全部56个方向和实际八卡集合通信的正确性。两台都通过机内检查后，仍需单独验收跨机通信。把H机的单卡结果算作八卡通过，可能在第一轮同步时才暴露问题。

**自测。** H机八张卡都能单独运算，只有包含7号的组合不正常，是否可以直接把训练改成七卡？题目每机都要八张整卡。先核对7号的注册结果、设备状态与通信路径，保留受影响范围。减少进程会改变训练并行度和全局批量，不能算原任务通过。
