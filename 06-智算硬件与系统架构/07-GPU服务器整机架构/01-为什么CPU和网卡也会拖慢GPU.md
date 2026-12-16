# 为什么CPU和网卡也会拖慢GPU

一台八卡服务器跑图像训练。来自远端存储的一批样本解码后占64MiB。换了数据加载进程的启动方式，GPU计算这批样本仍用6毫秒，前后两次计算之间的空白却变长了。先去查网络、换CPU，还是调GPU上的算子？

先给这段空白找个起点。假设程序按顺序接收样本、用CPU解码、从主机内存复制到GPU，再开始计算。下面是两次教学记录，每列单位都是毫秒，暂时关闭预取和流水线重叠。

| 运行 | 等远端数据到齐 | CPU解码 | 主机内存到GPU | GPU计算 |
|---|---:|---:|---:|---:|
| 甲 | 5 | 3 | 4 | 6 |
| 乙 | 5 | 3 | 8 | 6 |

乙多出的4毫秒全花在从主机到GPU的复制上。先把网络和解码拿掉，反复把一块预先填好的缓冲区里的数据送往同一张GPU。若差异仍在，就沿着主机内部的路径往回查。

## 一台机器里的内存也分远近

![浪潮双路EPYC主板的内存条与CPU散热器](https://www.servethehome.com/wp-content/uploads/2021/07/Inspur-NF5488A5-Dual-AMD-EPYC-and-32x-DDR4-DIMMs.jpg)

ServeTheHome实拍 · 浪潮双路EPYC主板的内存条与CPU散热器　[看原图](https://www.servethehome.com/wp-content/uploads/2021/07/Inspur-NF5488A5-Dual-AMD-EPYC-and-32x-DDR4-DIMMs.jpg) · [出处](https://www.servethehome.com/inspur-nf5488a5-8x-nvidia-a100-hgx-platform-review-amd-epyc/)

看两块贴着白色标签的CPU散热器，旁边是一排排绿色内存条。双路主机中，每颗CPU都有自己直接连接的内存。两颗CPU可以访问彼此那边的内存，但有些访问还要经过处理器之间的互连。这个距离差会影响访问时间和可用带宽，叫作非统一内存访问，简称NUMA。具体分几个节点由平台和设置决定，不能靠数散热器确定。

![DGX A100的PCIe、GPU与NVSwitch连接](https://docs.nvidia.com/dgx/dgxa100-user-guide/_images/dgxa100-system-topology.png)

英伟达拓扑原图 · DGX A100的PCIe、GPU与NVSwitch连接　[看原图](https://docs.nvidia.com/dgx/dgxa100-user-guide/_images/dgxa100-system-topology.png) · [出处](https://docs.nvidia.com/dgx/dgxa100-user-guide/introduction-to-dgxa100.html#dgx-a100-system-topology)

这张图换成了英伟达DGX A100。先找左侧GPU 0，沿上方的线追到紫色PCIe交换芯片，再到CPU 0。两颗CPU之间的横线标作Infinity Fabric。假如输入放在CPU 1附近的内存里，目标却是CPU 0这边的GPU，传输可能多经过这段互连。哪怕程序一直在同一个进程里运行，也会有这种差别。

[第一次读八卡服务器](../../02-知识点/K03-第一次读八卡服务器.md)讲过设备亲和性。这里再区分三个位置。GPU接在哪边，准备数据的CPU线程在哪边运行，存放数据的物理内存页落在哪边。只把线程移到GPU附近，之前分配的内存页未必跟着移动。

## 固定GPU和CPU，只改变主机内存的位置

下面是Linux单卡对照练习。只在作业已分配一张空闲测试卡、允许访问两个内存节点时做。先查当前进程允许使用的资源，再对照[英伟达拓扑说明](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。

```bash
nvidia-smi topo -m
numactl --hardware
grep -E '^(Cpus|Mems)_allowed_list' /proc/self/status
```

假设目标卡的NUMA亲和节点是0，节点0里的逻辑CPU 4可用，内存节点0和1都允许使用。下例中的编号只对应这份假设。换机器后按上面的结果替换。若只允许使用一个节点，或看不到设备亲和性，这一轮就无法验证远近差异。

[分配策略](https://man7.org/linux/man-pages/man8/numactl.8.html)在新进程启动前指定。每次固定在CPU 4，依次使用近端、远端、再回近端。用[固定页内存](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)避免普通可分页内存可能多出的一次暂存。预先分配好两端缓冲区，填充数据和初始化设备都放在计时之外。

```bash
for node in 0 1 0
do
  echo "请求内存节点 $node"
  numactl --physcpubind=4 --membind="$node" python3 - <<'PY'
from pathlib import Path
from statistics import median
import torch

if torch.cuda.device_count() != 1:
    raise SystemExit("请在仅有一张可见测试卡的作业中运行")

src = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
src.fill_(1)
dst = torch.empty(src.numel(), dtype=src.dtype, device="cuda")
dst.copy_(src)
begin = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
times = []
for i in range(9):
    begin.record()
    dst.copy_(src, non_blocking=True)
    end.record()
    end.synchronize()
    if i >= 2:
        times.append(begin.elapsed_time(end))
print("复制耗时中位数，毫秒", round(median(times), 3))

lo, hi = src.data_ptr(), src.data_ptr() + src.numel()
ranges = set()
for row in Path("/proc/self/maps").read_text().splitlines():
    a, b = (int(x, 16) for x in row.split()[0].split("-"))
    if a < hi and b > lo:
        ranges.add(a)
for row in Path("/proc/self/numa_maps").read_text().splitlines():
    fields = row.split()
    if int(fields[0], 16) in ranges:
        print("缓冲区所在映射的页数", [x for x in fields if x.startswith("N")])
PY
done
```

每个元素是1字节，所以缓冲区正好64MiB。[CUDA事件](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)记录复制的起点和终点，等终点完成再读时间。最后几行按地址范围查[Linux内存页分布](https://man7.org/linux/man-pages/man7/numa.7.html)，只打印各节点的页数。比如`N1=16384`表示该映射在节点1上有16384页。按每页4KiB算，刚好64MiB。

**先查页数，再看时间。** 对应映射可能比张量大。若两轮页都落在同一节点，或映射混有大量其他页、看不出缓冲区归属，就不能说已经比较了本地和远端。若页分布确实随设置切换，耗时也稳定地先升再降，才有依据回到原作业检查数据加载线程和缓冲区。前后两次近端成绩相差很大时，还要排除其他任务争用。

## 什么时候回头查网卡

![超微H200服务器靠近网卡的PCIe交换板](https://www.servethehome.com/wp-content/uploads/2025/01/Supermicro-SYS-821GE-TNHR-Front-CPU-Tray-NIC-PCIe-Switch-Board-2-800x534.jpg)

ServeTheHome实拍 · 超微H200服务器靠近网卡的PCIe交换板　[看原图](https://www.servethehome.com/wp-content/uploads/2025/01/Supermicro-SYS-821GE-TNHR-Front-CPU-Tray-NIC-PCIe-Switch-Board-2-800x534.jpg) · [出处](https://www.servethehome.com/supermicro-sys-821ge-tnhr-8x-nvidia-h200-gpu-air-cooled-bluefield-intel-xeon-astera-broadcom/2/)

这是超微一台H200服务器，画面中间有一块带银色散热片的PCIe交换板。按评测的走线说明，侧面这组连接涉及网卡和存储。接收远端样本时，即使GPU还有余量，发送端读取慢、链路拥塞或主机收包不及时，都可能让下一批数据迟到。

保持样本和解码方式不变，让同一份压缩数据从本机内存回放。若等待明显缩短，就沿远端存储、网络、收包线程逐段查。仅凭回放变快，无法单独认定网卡有问题。若跨机训练采用[GPUDirect RDMA](../../02-知识点/K17-GPUDirect与集合通信.md)直接访问GPU显存，通信路径就与这里的主机缓冲区复制不同，不能拿上面的速度代替网络实测。

## 回到开头算一次

**问题。** 若乙的复制能从8毫秒降回4毫秒，单批时间能减半吗？

乙原来用22毫秒，改后用18毫秒，缩短约18.2%。复制这一步快了一倍，其他阶段仍用14毫秒。若实际作业能把复制与上一批计算重叠，还要在时间线上看究竟少等了多久。

对8卡A100和8卡H200分别选一张已分配的卡，重新确认节点和CPU编号。先比较同一台机器里的两种内存位置，再讨论两台主机的差异。上表和页数均为演算，未在两台设备上采样。
