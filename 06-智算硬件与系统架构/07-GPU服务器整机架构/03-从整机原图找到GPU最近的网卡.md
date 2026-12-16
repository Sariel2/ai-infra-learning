# 从整机原图找到GPU最近的网卡

把A机一张A100上的64MiB数据发给H机的一张H200。两边的程序都只看得到一张GPU，都叫它0号。有人提议把两端的通信设备也都选成`mlx5_0`。这套选法有个漏洞。程序里排第一的GPU，可能装在机箱里的最后一个位置。即使确定了物理位置，网卡也有自己的编号。

这一节把“最近”限定为**在已经分给作业、能够互通的端口中，找出到本机目标GPU经过较少PCIe交换层级、尽量不用跨主机桥的一路**。它是第一次对照实验的起点。实际哪一路最快，还要用传输结果判断。

## 从DGX A100的GPU托盘往上追

![DGX A100的PCIe、GPU与NVSwitch连接](https://docs.nvidia.com/dgx/dgxa100-user-guide/_images/dgxa100-system-topology.png)

英伟达拓扑原图 · DGX A100的PCIe、GPU与NVSwitch连接　[看原图](https://docs.nvidia.com/dgx/dgxa100-user-guide/_images/dgxa100-system-topology.png) · [出处](https://docs.nvidia.com/dgx/dgxa100-user-guide/introduction-to-dgxa100.html#dgx-a100-system-topology)

看中间一排八个绿色方块。先找到最左侧的GPU 0。它在GPU托盘上，向下的彩色线通向NVSwitch，负责和机内其他GPU交换数据。走这条线可以找同伴，却找不到接出机箱的网络接口。

把视线重新放回GPU 0，沿浅紫色的线向上。第一个带缺口的紫色方块是PCIe交换芯片。它可以在多条PCIe链路之间转发请求。同一个方块下面还接着GPU 1，左边连着两个橙色的网卡符号。往上经过另一条连接，才到蓝色的CPU 0。

现在比较两种选法。网卡和GPU 0都接在左边这颗交换芯片上，若允许设备间直接通信，传输有机会在这个分支内完成。若选了GPU 7上方最右边的网卡，图上通往它的路径得经过两侧主机接口和处理器间的Infinity Fabric。即使对外的网线速率一样，本机搬运条件也变了。

**主机桥**把CPU和内存所在的系统接到PCIe总线上。图上往CPU方向走，意味着可能经过这个接口。不能据此说每个字节都要由CPU核心执行一次复制。数据是否还要经过主机内存暂存，另看[上一节的内存路径](02-两颗CPU怎样分管内存和设备.md)。

### 左边的两个橙色符号对应哪两个插口

![DGX A100背面集群网卡和存储网卡的槽位](https://docs.nvidia.com/dgx/dgxa100-user-guide/_images/network-ports.png)

英伟达手册原图 · DGX A100背面集群网卡和存储网卡的槽位　[看原图](https://docs.nvidia.com/dgx/dgxa100-user-guide/_images/network-ports.png) · [出处](https://docs.nvidia.com/dgx/dgxa100-user-guide/introduction-to-dgxa100.html)

看图上方的PCI slots。两侧0至3和6至9划在集群网络下，中间的4和可选的5划在存储网络下。先按用途排除不属于计算网络的端口。不能把拓扑图从左到右的网卡符号直接套到这张背面图上，两张图没有给出这种顺序保证。

打开[DGX A100手册的Network Port Mapping表](https://docs.nvidia.com/dgx/dgxa100-user-guide/introduction-to-dgxa100.html)，找槽位2。表中PCI总线位置是`ba:00.0`。如果槽位5没有装选件，对应的RDMA设备名是`mlx5_6`。装上选件后，这一行变成`mlx5_8`。同一块后面板位置，软件里的名字却可能因其他设备的存在而改变。这也解释了为什么拿另一台同型号服务器的配置照抄，选出来的会是另一块网卡。

## 到DGX H200上，先分清两种ConnectX-7

![DGX H100与H200的整机互连](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/dgx-h100-system-topology.png)

英伟达拓扑原图 · DGX H100与H200的整机互连　[看原图](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/dgx-h100-system-topology.png) · [出处](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html#dgx-h100-200-system-topology)

这是英伟达给DGX H100和H200共用的整机图。先在底边图例里找到蓝色和橙色的网卡。上方蓝色的ConnectX-7靠近存储设备分支。中间两组浅色背景里各有四个橙色图标，代表集群网络模组中的控制器。只按芯片名称在清单里搜索，两种设备都可能出现。

从右下方的GPU 7向上看。它上方是右边模组最靠外的一路，继续向上可以找到CPU 1。再向左比较GPU 0，它对应另一组模组和CPU 0。图里的橙色符号表示网络设备，不能因为图标排在CPU和GPU之间，就推断所有主机到GPU的流量都要经网卡处理。这张图也没有逐级标出每个PCIe桥。要数桥，得查实际总线树。

![DGX H100与H200的网卡模组分解和端口映射](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/network-modules-2.png)

英伟达手册原图 · DGX H100与H200的网卡模组分解和端口映射　[看原图](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/network-modules-2.png) · [出处](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)

上半幅拆开了两块散热罩，下面各有一组控制器。再往下的中介板一端连CPU，另一端经机箱中板连GPU托盘。网络信号则通过机内线缆到后面板的OSFP接口。沿右下方标着CPU 0的连接器往上看，能发现图中Network Module 0放在右侧。上一张整机图却把CPU 0画在左侧。读图要跟着标号走。

找最左边开口下的P1和P2，再核对[手册表5与表6](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html#network-modules)。表5给出总线位置，表6把网络模组、控制器和GPU对应起来。以下三行都来自这份参考机型手册。

| 面板位置 | PCI位置 | RDMA设备 | 模组编号 | GPU编号 |
|---|---|---|---|---|
| OSFP1P1 | `dc:00.0` | `mlx5_11` | 1 | 7 |
| OSFP1P2 | `9a:00.0` | `mlx5_6` | 1 | 4 |
| OSFP4P2 | `18:00.0` | `mlx5_0` | 0 | 0 |

对这份手册里的GPU 7，优先核对的是第一个开口的第一路。若只根据“它是最右边的GPU”去挑最右边的接口，就会走错方向。两台实际服务器只知道各有八张卡，是否采用DGX设计仍待确认。

## 在Linux里把三个名字对起来

先记住一个可以跨工具对照的字段。PCI设备在本机当前枚举下有一个位置，叫PCI地址。以虚构的`0000:41:00.0`为例，依次是域、总线、设备号和功能号，通常按十六进制显示。后面三项的英文首字母组成BDF。域号也要保留，免得不同域下的相同BDF混在一起。

在两台机器各自的作业环境运行以下只读查询。这里不依赖两机网络已经互通，也不提交GPU任务。

```bash
nvidia-smi --query-gpu=index,name,pci.bus_id --format=csv
nvidia-smi topo -m
lspci -D -t
lspci -D -PP -nn
rdma link show
```

若程序只看到一张卡，先从作业分配记录或CUDA运行时的`cudaDeviceGetPCIBusId`取得程序0号设备的PCI地址。再去第一条命令的列表里找相同地址。容器里的可见顺序、主机管理工具的索引和CUDA设备号可能各不相同。对整卡做这个练习，若分到的是共享同一物理GPU的MIG实例，PCI地址只能定位到父设备，还需核实分配到的实例。

下面是两份**虚构的输出摘录**，只保留需要核对的字段。为便于比较，把两机的行放到同一表里。这里没有沿用上面DGX手册中的PCI地址。

| 主机 | 进程设备0的PCI地址 | 管理工具对应行 | 到NIC0 | 到NIC1 | NUMA亲和节点 |
|---|---|---|---|---|---|
| A机 | `0000:41:00.0` | GPU2 | PIX | SYS | 0 |
| H机 | `0000:c1:00.0` | GPU7 | SYS | PIX | 1 |

题目再给两行NIC图例。A机的NIC0是`mlx5_2`，NIC1是`mlx5_6`。H机的NIC0是`mlx5_0`，NIC1是`mlx5_11`。这两台机器里的NIC0没有共同的物理含义。

按[英伟达拓扑图例](https://docs.nvidia.com/deploy/nvidia-smi/index.html)，PIX表示只需经过很短的PCIe交换路径。PXB会经过多级PCIe交换，但没有跨主机桥。PHB经过主机桥，NODE还涉及同一NUMA节点内不同主机桥之间的连接。SYS要经过节点之间的系统互连。这里先选A机的NIC0和H机的NIC1。若两端没有接入同一张可通信的网络，这个组合还不能用。

### 从网卡名回查PCI分支

在A机用下面的例子核对。到H机要把第一行改成那台机器图例中选到的设备。只读作业可见的设备信息。

```bash
dev=mlx5_2
path="/sys/class/infiniband/$dev/device"
readlink -f "$path"
cat "$path/numa_node"
cat "$path/local_cpulist"
```

假设A机返回的真实路径末尾依次出现`0000:40:02.0`和`0000:42:00.0`。后者就是要在[lspci的设备树](https://man7.org/linux/man-pages/man8/lspci.8.html)里找的网卡功能。若前面GPU清单把域写成八位的`00000000`，按数值与四位的`0000`对照即可。不要把地址里的41当成第41张卡。

把同一次查询里两条设备路径的末尾摘出来，省略相同的域号和更上层的桥。下面仍是模拟数据。

| 设备 | 上游路径中的一段 | 末端设备 | 节点 |
|---|---|---|---|
| A机GPU2 | `3f:00.0/40:01.0` | `41:00.0` | 0 |
| A机的`mlx5_2` | `3f:00.0/40:02.0` | `42:00.0` | 0 |

两行在`3f:00.0`处相同，之后分到两个不同的下行桥。若继续查这三个桥的设备类型，确认它们属于同一颗交换芯片，就能解释这次PIX是怎样来的。只看末端的41和42相差一，无法得出这个结论。

在`-t`的树里分别找到总线41和42上的目标设备，沿上级桥往回找它们第一次汇合的位置。`-PP`会列出经过各级桥的路径，可以对着核查。若一直回溯到不同处理器才汇合，先检查选中的NIC图例、主机和设备可见范围，别急着解释速度。

[内核的PCI设备说明](https://www.kernel.org/doc/Documentation/ABI/testing/sysfs-bus-pci)规定，`numa_node`返回负一表示归属未知。即使GPU和网卡都返回0，也只能说明节点相同，仍可能分别挂在不同主机桥下。最后还要从`rdma link show`确认对应的端口号和状态。同一张多口网卡的不同端口可能共享一个PCI功能，只有设备地址还不够。

## 自测与详解

**在这份样例里，H机的程序只看见0号卡，能否用手册中GPU 0的对应口？** 先看进程0号的PCI地址。它匹配的是管理工具的GPU7，样例里到NIC1是PIX。再查图例，得到`mlx5_11`。这一步靠样例里的实际对应关系得到答案，不能反过来拿手册证明这台机器就是DGX。

**两端都选了PIX，64MiB为什么仍要5毫秒？** 若假定单向链路为200Gb/s，传输下限为`67108864 × 8 ÷ 200000000000`秒，约2.684毫秒。5毫秒对应约13.42GB/s有效带宽。两者之间的差额还包括可能的排队、缓冲区准备和等待，单凭PIX不能定位。

验证时固定远端、消息长度和并发，只在本机换一条同速且可达的路径，先比较主机缓冲区，再比较[直接访问显存的路径](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)。同时核对端口收发增量与通信库实际选路。若两端口流量都没有对应变化，应先查作业是否走了其他设备。若换口也换了交换网络，就不能把全部差异归给PCIe。具体操作接[两台八卡的跨机通信](../../03-经典框架与实战/两台八卡的跨机通信.md)。本课没有在A机或H机上实测。
