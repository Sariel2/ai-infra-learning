# 两颗CPU怎样分管内存和设备

A机有8张A100，H机有8张H200。假设A机向H机发送64MiB数据，H机先把它接到主机内存，再交给一张H200。你把接收线程固定到了这张卡附近的CPU，复制用时却没有下降。下一步要查的，是谁最早把数据写进了这块内存。

[上一节](01-为什么CPU和网卡也会拖慢GPU.md)用内存策略比较了同一张卡读取近端页和远端页的区别。这一节把申请内存、初始化、接收和送给GPU拆开。四件事可能发生在不同的线程上。两台机器的主板配置都还没有核实，下面的整机照片、原理图和练习数据要分开看。

## 从一排内存条找到负责它的CPU

![浪潮NF5488A5双路主板上的DDR4内存条和两组散热器](https://www.servethehome.com/wp-content/uploads/2021/07/Inspur-NF5488A5-Dual-AMD-EPYC-and-32x-DDR4-DIMMs-2.jpg)

ServeTheHome实拍 · 浪潮NF5488A5双路主板上的DDR4内存条和两组散热器　[看原图](https://www.servethehome.com/wp-content/uploads/2021/07/Inspur-NF5488A5-Dual-AMD-EPYC-and-32x-DDR4-DIMMs-2.jpg) · [出处](https://www.servethehome.com/inspur-nf5488a5-8x-nvidia-a100-hgx-platform-review-amd-epyc/)

先看左下方白色标签下的金属散热器，再看右上方另一组。下面各有一颗AMD EPYC处理器。两组之间并排插着绿色内存条，靠近画面边缘还有其他内存条。判断其中一条由哪颗CPU管理，得看主板把插槽的信号线接到了哪里。照片上离谁近，只能当作查图的线索。

内存条保存数据。处理器里的**内存控制器**负责把对物理地址的访问变成内存能执行的命令，安排什么时候读、什么时候写。控制器到内存条之间传递命令和数据的通路叫内存通道。相邻的一段地址可以分散到多个通道，提高并行访问能力。因此，64MiB缓冲区落在同一个内存节点，也有可能用到多根内存条。

![联想ThinkSystem SR645 V3的双路处理器、内存与PCIe连接](https://lenovopress.lenovo.com/assets/images/LP1607/SR645-V3-block-diagram.png)

联想服务器架构原图 · 联想ThinkSystem SR645 V3的双路处理器、内存与PCIe连接　[看原图](https://lenovopress.lenovo.com/assets/images/LP1607/SR645-V3-block-diagram.png) · [出处](https://lenovopress.lenovo.com/lp1977-tuning-uefi-settings-4th-gen-amd-epyc-processor-servers)

换一台机器看连接。图中的SR645 V3用DDR5，前一张照片是DDR4。这里借它看双路结构，不把它的通道数套到浪潮服务器上。

先找左边蓝色的CPU 1。往左是标着DDR5的一组红线，往下是通往PCIe扩展位置的蓝线。沿橙色的xGMI连线向右，才到CPU 2。这组处理器之间的互连可以传递远端内存请求和返回的数据。两边都能访问整机的内存，代价却和访问从哪边发起有关。

设CPU 1上的一个核心要读一行数据，沿途缓存都没命中，数据也没有被别的核心改写。如果物理页归右边的内存控制器管理，请求得越过两颗处理器之间的互连，取得的数据再传回来。对CPU 2这边的核心，同一行数据却在本地。内存访问代价取决于访问者和物理页的相对位置，这就是非统一内存访问，简称NUMA。

## 两个插槽为什么可能有四个节点

插槽的英文是socket，回答主板上有几个安装处理器的位置。操作系统看到的逻辑CPU是可以调度线程的执行位置，一颗处理器里有许多个。NUMA节点则描述一组处理器资源与内存的局部关系。机器上这三套编号分别产生。

![戴尔展示的第二代AMD EPYC处理器四个象限与内存通道](https://i.dell.com/assetlink/img/global/-dl12v988-original.png)

戴尔架构原图 · 戴尔展示的第二代AMD EPYC处理器四个象限与内存通道　[看原图](https://i.dell.com/assetlink/img/global/-dl12v988-original.png) · [出处](https://www.dell.com/en-us/infohub/articles/numa-configuration-settings-on-amd-epyc-2nd-generation)

图中虚线划开四个区域，蓝色的CCD是容纳处理器核心的小芯片。每个区域旁边都有通向内存的连线。这里画的四个区域都在一颗处理器内。戴尔用NPS表示每个插槽划分几个NUMA节点。在文中支持相应模式的平台上，NPS1把整颗处理器作为一个节点，NPS2把它划成两个，NPS4可以按象限划成四个。

于是，两颗处理器各划成两个节点，Linux就可能列出四个节点。在这种布局中，节点0访问节点1可能仍在同一颗处理器里。只有把节点和插槽对起来，才能知道有没有跨处理器。由此也能看出，刚才那张图里的CPU 1和命令输出中的逻辑CPU 1含义不同。

在A机和H机各自的测试环境里分别查询。以下命令只读取本机信息，节点号只在所在机器里有意义。

```bash
lscpu -e=CPU,CORE,SOCKET,NODE
numactl --hardware
grep -E '^(Cpus|Mems)_allowed_list' /proc/self/status
```

第一条把逻辑CPU、核心、插槽和节点排在同一行。第二条列出节点上的CPU、内存和距离表，表里的相对距离不能直接当成纳秒。第三条看当前命令继承的CPU和内存节点许可。若作业运行在容器中，能看见一整台机器的拓扑，也可能只获准使用一小部分资源。

## 申请64MiB，为什么还不知道它在哪

先讨论Linux里新建的私有匿名映射，也就是没有文件作为后备、仅供当前进程私用的一段地址。程序申请成功时可以先得到连续的虚拟地址。它第一次写到某一页时，系统才可能需要为这页分配实际内存。只读一片尚未写过的区域，还有可能读到共享的零页。

在[Linux默认内存策略](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html)下，发生这次分配的线程通常优先取得本地内存。这种由第一次实际访问影响页面归属的现象常叫first touch。对[这类匿名映射](https://man7.org/linux/man-pages/man2/mbind.2.html)，最容易控制的是谁来做第一次写入。

假设H机的进程启动时有两个线程。初始化线程在节点1上，把整块内存清零。随后节点0上的工作线程用它收数据。即便程序始终使用同一个指针，节点0上的线程也可能一直在用节点1的页。改变工作线程的CPU亲和性，只是改变它获准在哪些逻辑CPU上运行，已经分配的页面不会因此立即跟着移动。

有几个条件会改变预测。分配器交回的可能是用过的页。显式内存策略可以限定节点或要求交错分配。当前节点内存紧张时可能退到其他允许的节点。自动NUMA平衡还可能在运行中迁移部分普通页面。为设备传输锁定的页面迁移受限，也可能在注册或预分配时就已落实。对这些缓冲区，应该直接查页的分布。

### 用一次初始化验证猜想

先在普通Linux测试进程中观察首次写入，不需要GPU。以下例子只在当前测试进程里改变线程可运行的位置。把示例中的4和36换成上面查到的两个不同节点上获准使用的逻辑CPU。若找不到这样的两个位置，就保留纸面练习。

```bash
python3 -B - 4 36 <<'PY'
import ctypes
import mmap
import os
import sys
from pathlib import Path

first, second = map(int, sys.argv[1:])
if not {first, second} <= os.sched_getaffinity(0):
    raise SystemExit("示例CPU不在允许范围")
size = 64 * 1024 * 1024
buf = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
base = ctypes.addressof(ctypes.c_char.from_buffer(buf))
for cpu, start in [(first, 0), (second, size // 2)]:
    os.sched_setaffinity(0, {cpu})
    for p in range(start, start + size // 2, mmap.PAGESIZE):
        buf[p] = 1
span = f"{base:x}-{base + size:x}"
if not any(r.split()[0] == span for r in Path("/proc/self/maps").read_text().splitlines()):
    raise SystemExit("映射与其他区域合并，不能单独统计")
for row in Path("/proc/self/numa_maps").read_text().splitlines():
    if row.split()[0] == f"{base:x}":
        print([x for x in row.split() if x.startswith(("N", "kernelpagesize_kB="))])
PY
```

假定普通页为4KiB，64MiB共有16384页。若两半都在首次写入的节点取得普通页，预计各8192页。重新起一个进程，把两个参数改成同一个允许使用的逻辑CPU，再看是否集中到一边。若[页分布记录](https://man7.org/linux/man-pages/man7/numa.7.html)和预测不同，要先核对策略、页大小、节点可用内存和映射范围。这里每页只写了一个字节，不能拿执行时间当作搬运64MiB的速度。

## 接收线程、网卡和中断各自靠近谁

回到H机。假设网卡和目标GPU都靠近节点0，接收缓冲区按刚才的练习分成两半。再假定设备到节点1的内存必须跨处理器，网卡写满64MiB后GPU再读一遍。

- 网卡通过DMA向主机内存写入，远端一半有32MiB数据要去节点1。
- GPU从主机内存读取，这32MiB又要从节点1回来。
- 两个方向合计有64MiB有效数据跨过处理器互连。网络上仍只接收了一份64MiB。这里忽略缓存一致性、协议和额外复制，不能据此预测某个硬件计数器的精确读数。

网卡完成工作时，可以通过中断通知CPU，也可以由程序主动轮询完成队列。中断交给哪个核心处理，还有独立的[中断亲和性设置](https://docs.kernel.org/core-api/irq/irq-affinity.html)。例如，在能看到中断信息的测试环境查看`/proc/interrupts`，找到相关队列的中断号，再查看对应的`smp_affinity_list`和可用时的`effective_affinity_list`。前者看允许范围，后者看实际生效范围。观察两次计数差才能知道哪个核心在这段时间处理过中断。轮询时，中断少也可能有大量数据经过。

**自测。** 把接收线程、内存页和中断都移到节点0，就能保证网卡直接写到H200显存吗？

不能。设备挂在哪个PCIe分支由硬件决定。若要走[GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)，还要有平台、驱动和通信库的支持，并能访问登记好的显存。直接写显存时，上面算出的两次主机暂存访问就不适用了。A机的发送方向还得单独核对。

在两台八卡机器上分别保留一个已分配的设备组合。先固定线程和设备，按上一节切换主机页的位置。再固定页分布和设备，只换提交线程所在的核心。若只有前者稳定改变复制时间，就优先查页的位置。若只有后者改变端到端等待，就把提交和完成处理分开计时。上述数字都是推演，未在A机或H机实测。
