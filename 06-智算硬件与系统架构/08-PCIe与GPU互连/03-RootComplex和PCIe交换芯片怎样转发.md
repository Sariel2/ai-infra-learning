# Root Complex和PCIe交换芯片怎样转发

[上一课](02-从一对差分线到PCIe链路.md)算过一段Gen4 x16链路传送64MiB的理想时间。现在把A机的网卡接上去。一张GPU里已经有数据，网卡要把它送到H机。第一条与读取这块数据有关的PCIe请求，是谁发给谁的？

先把三个方向记在纸上。跨机的业务数据从A到H。A机内部，网卡向GPU提出读请求，GPU把数据交给网卡。H机内部，网卡又要把收到的数据写到GPU。这三个动作有人负责发起，有人负责接收。要在一台八卡机器里找到它们经过的端口，先要读懂设备怎样接在一起。

## 从CPU下面的第一个端口开始

![DGX A100的PCIe、GPU与NVSwitch连接](https://docs.nvidia.com/dgx/dgxa100-user-guide/_images/dgxa100-system-topology.png)

英伟达拓扑原图 · DGX A100的PCIe、GPU与NVSwitch连接　[看原图](https://docs.nvidia.com/dgx/dgxa100-user-guide/_images/dgxa100-system-topology.png) · [出处](https://docs.nvidia.com/dgx/dgxa100-user-guide/introduction-to-dgxa100.html#dgx-a100-system-topology)

用英伟达DGX A100作为读图样本。先看左半边。CPU 0下方的紫色方框是PCIe交换芯片。最左边那一颗，下方连着GPU 0和GPU 1，左边连着两个橙色的网卡图标，上面还有存储设备。图中GPU下方通向绿色NVSwitch的彩色线条，留到[机内GPU互连课](01-桥接组与交换网络的区别.md)再读。

如果你负责给这组设备写驱动，首先得知道CPU从哪里进入这棵设备树。[Linux主机控制器文档](https://docs.kernel.org/PCI/controller/pci-controller-drivers.html)把这部分结构拆开介绍。

- **根复合体（Root Complex，RC）。** 它把主机的处理器、内存系统与PCIe层次结构接起来。在现代服务器里，相关功能可以集成在处理器内部。方框图上只画了CPU，仍可能包含这些功能。
- **主机桥（Host Bridge）。** 主机通过它访问下面的PCI设备。例如处理器访问某段映射到设备的地址，主机侧要把这次访问送入正确的PCI层次。
- **根端口（Root Port）。** 从这里出发可以接一段具体的PCIe链路。一个根复合体可以有多个根端口。操作系统枚举时，根端口表现为一座桥，下面的端点或交换芯片是它所在分支的设备。
- **端点（Endpoint，EP）。** 回到图里的GPU和网卡。它们能响应别人对设备的访问，也能主动发起数据搬运。“端点”描述设备在拓扑中的位置，没规定只能接收。

这些名词描述功能关系。不能因为看到四个名词，就在实物板上找四颗独立芯片。

## 两个设备都在交换芯片下面，数据还要上行吗

把刚才左边的紫色方框单独拿出来。连接主机方向的端口叫上游端口，朝外接GPU、网卡等设备的叫下游端口。每个端口有自己的链路。上下游在说哪边离根更近，实际数据可以双向走。

假设网卡从主机内存读取一块数据。请求从网卡进交换芯片，要经上游端口去主机侧。返回的数据又沿上游链路进入交换芯片，送到网卡。若GPU也在从主机取数据，两个设备就可能争用上游链路的同一方向。

另设一组数字，方便算清共享的代价。假设两台下游设备各有一条Gen4 x16，上游也只有一条Gen4 x16。两台设备同时各从主机取64MiB。若两笔传输完全重叠，且两份数据都必须走这条上游链路，合计128MiB除以单向上限31.51GB/s，光这一段就至少需要约4.26毫秒。两根下游链路各有多快，都不能让上游在2.13毫秒内送完这两份数据。

换回原题。如果同一颗交换芯片允许设备直接互访，目的地址又落在相邻的GPU上，来自网卡的请求有机会在两个下游端口之间转发。这时上游端口即使还在忙，也未必承担这64MiB的主要流量。这里说的是一种可行路径。真实机器是否采用它，还要看地址映射、转发策略和通信库实际选用的方式。

## 设备编号和数据地址分别解决什么问题

在Linux下，先用`lspci -D -t`看树，再用`lspci -D -nn`核对设备。按[lspci的地址写法](https://man7.org/linux/man-pages/man8/lspci.8.html)，若看见练习编号`0000:41:00.1`，从左往右拆成四个十六进制字段。

| 字段 | 示例 | 含义 |
|---|---|---|
| 域 | 0000 | 区分系统里的不同PCI域 |
| 总线 | 41 | 这个功能所在的总线 |
| 设备 | 00 | 该总线上的设备号 |
| 功能 | 1 | 该设备下的一个可独立枚举的功能 |

后三项合称BDF。它适合把GPU工具和网卡工具中的条目对应到同一棵PCIe树上。两张卡总线号相邻，未必挂在同一颗交换芯片下面。两个进程里同样叫0号的GPU，也可能对应不同设备。

找到了设备，怎么指定想读的是哪一段数据？配置空间里有一类基址寄存器，简称BAR。枚举时，系统了解设备需要多大的地址范围，安排好窗口并配置相应的桥。后续一次普通的内存读请求带的是目标地址。交换芯片依据各分支负责的地址范围决定请求往哪里走。

例如GPU可以用BAR窗口把一部分显存映射到其他设备能访问的地址范围。网卡要读出其中一段，必须先由驱动把允许访问的显存登记好，建立网卡可用的映射。应用拿到的CUDA指针、GPU的BDF、网卡可用于DMA的地址分别服务于不同环节。把其中一个数字直接填到另一个位置，不能完成这个过程。

## 一次读为什么会看到两个方向的包

PCIe把读、写和返回结果等动作组织成事务层包，英文缩写TLP。先看三张来自Xillybus的教学原图。原例是主机访问外设，每次只读写4字节。先认字段，再换成网卡向GPU取数。

![读取一个32位数的PCIe内存读请求](https://xillybus.com/media/tutorials/tlp-read-small.png)

Xillybus事务层教学图 · 读取一个32位数的PCIe内存读请求　[看原图](https://xillybus.com/media/tutorials/tlp-read-small.png) · [出处](https://xillybus.com/tutorials/pci-express-tlp-pcie-primer-tutorial-guide-1)

从左侧的DW 0读到DW 2，每一行是32位。右上角Length是1，表示要读一个32位字。下一行Requester ID标明谁发出请求，Tag为`0x0c`，由发起方用来区分尚未收回结果的请求。最后一行有地址，至此就结束了。请求里没有想读的那4字节。

![带有同一请求编号的PCIe读完成包](https://xillybus.com/media/tutorials/tlp-complete-small-2.png)

Xillybus事务层教学图 · 带有同一请求编号的PCIe读完成包　[看原图](https://xillybus.com/media/tutorials/tlp-complete-small-2.png) · [出处](https://xillybus.com/tutorials/pci-express-tlp-pcie-primer-tutorial-guide-1)

看回答里多出来的部分。第二行有Completer ID，说明由谁响应，Byte Count显示4。第三行把原来的Requester ID和Tag带回来。最后一行才出现要取的`0x12345678`。这种带回数据的完成包叫Completion with Data，常简写为CplD。

为什么有Requester ID还需要Tag？同一张网卡可以连续发出许多次读取。如果先发的那笔等得久，后发的先回来，只靠网卡编号就分不清该把这4字节放到哪一笔请求里。把发起者和标签配对，才能找到那条尚未完成的记录。一次较大的读取也可能分多个完成包返回。

![把数据装进请求的PCIe内存写事务](https://xillybus.com/media/tutorials/tlp-write3.png)

Xillybus事务层教学图 · 把数据装进请求的PCIe内存写事务　[看原图](https://xillybus.com/media/tutorials/tlp-write3.png) · [出处](https://xillybus.com/tutorials/pci-express-tlp-pcie-primer-tutorial-guide-1)

再看写请求。地址下面紧跟着数据，发送方已经把要写的值装进包里。普通PCIe内存写属于posted write，协议不要求接收它的目标再为每笔成功写入送回一个事务层完成包。即使相邻端口确认收到了链路上的包，也不能据此断定对端GPU的程序已经读到了新值。

## 把64MiB沿原路走一遍

![从设备到GPU的GPUDirect RDMA访问](https://docs.nvidia.com/cuda/gpudirect-rdma/_images/gpudirect-rdma-within-linux-device-driver-model.png)

英伟达GPUDirect RDMA原理图 · 从设备到GPU的GPUDirect RDMA访问　[看原图](https://docs.nvidia.com/cuda/gpudirect-rdma/_images/gpudirect-rdma-within-linux-device-driver-model.png) · [出处](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)

下面两个绿色框分别是第三方设备和GPU。在本题里，左边换成网卡。黄色双向箭头表示它们可以直接访问彼此的资源。实际走线还得沿着上方的PCIe结构找，不能把这根箭头当作一条另外焊上的专用线。

假设A机发起普通的RDMA Write，两端的GPU显存都完成了登记，通信库也确认使用直接路径。

| 位置 | 谁发出请求 | 64MiB载荷走哪边 |
|---|---|---|
| A机 | 网卡向本机GPU发出一批PCIe内存读请求 | GPU经完成包把数据送回网卡 |
| 两机之间 | A机网卡按网络协议向H机传输 | 从A机发往H机 |
| H机 | 网卡发出带数据的PCIe内存写请求 | 从H机网卡写入本机GPU的目标区域 |

把一次网卡读取暂设为512字节，每次都恰好能按这个大小读取，64MiB就要131072次请求。若每个读完成包恰好装256字节有效数据，就有262144个带数据的完成包。实际还受最大读请求大小、最大有效载荷和地址边界等影响。这两个数用来说明，同一笔应用层写入可以引起大量本机读事务。它们也不等于网线上以太网帧的数量。

还要分清三个“完成”。A机GPU算完，网卡才能读源数据。网卡报告某项网络操作完成，要按对应操作的语义理解。H机GPU要安全消费新数据，还需要通知和正确的可见性同步。详见[K17的内存登记与读写顺序](../../02-知识点/K17-GPUDirect与集合通信.md)。

## 看得见同一颗交换芯片，为何还可能绕路

[Linux内核的点对点DMA说明](https://docs.kernel.org/driver-api/pci/p2pdma.html)指出，交换芯片上的访问控制服务ACS会影响设备间的转发。某些重定向配置要求请求或完成包先往上游走。到了主机桥，平台还得支持把这类事务转回目标设备。**经过主机侧的桥和把数据复制到主机内存，是两件不同的事。** 前者描述包经过哪里，后者意味着主机内存中确实有一块承接数据的缓冲区。

再看IOMMU。它负责设备发起的内存访问所涉及的地址转换和隔离。[英伟达GPUDirect RDMA文档](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)描述的路径要求相关设备对物理地址的理解一致，非一一对应的地址转换可能使这种路径无法使用。还要核对根复合体、平台、驱动和虚拟化环境。不能仅凭一个开关的名称断定已经直连，更不能为了验证猜测擅自改掉隔离策略。

**自测。** 两台八卡服务器各挑一组GPU和网卡，拓扑标签都显示PIX。A机发送比H机发送慢，能判断是哪台机器的交换芯片有问题吗？

还不能。对调方向时，同时更换了源端读路径和目的端写路径。先让两边分别记录GPU与网卡对应的BDF、共同上游桥、每段链路当前速度和宽度，再核对通信库记录的缓冲区类型和实际传输方式。若两端的主机内存测试相近，显存测试才出现差异，就继续区分发送端读取、接收端写入和是否中转。这里没有采集现场数据，英伟达的参考系统也无法代替实际机器的拓扑。
