# 从SSD到显存，哪一段能绕开主存

请先看一眼A100服务器的背板。SSD插在机箱前面，GPU装在底板上，中间没有一根专门叫作GDS的线。那句“把数据从盘直接读进显存”到底是怎么做到的？

要把问题拆成两件事。**谁决定读哪一段，谁真正搬那一段。** 加载器在CPU上打开文件、检查版本与权限、确定张量位置、申请显存并发出请求。搬几百GiB权重时，沿途是否必须在系统主存里先放一份，才是GPUDirect Storage（GDS）要改变的地方。

## 第一条路，先读到主存，再复制到GPU

以一次冷启动为例。进程在本地NVMe文件上做普通缓冲读取，所需页面不在页缓存。Linux需要先把文件区间映射到设备上的块，构造I/O请求。控制器从NAND读出目标页，做必要的纠错，经PCIe把数据写到系统内存。这里的DMA表示设备按事先建立的映射搬数据，CPU不用亲自逐个字节复制。

接下来还有一段。用普通`read`时，内核通常从页缓存把内容复制到用户缓冲。若使用`mmap`，进程可以通过映射看到缓存页，首次访问仍可能缺页。最后，加载器还得发起主机到设备的复制，把数据放入目标GPU的显存。使用可分页的主存时，运行库还可能先暂存到锁页区。采用可复用的锁页缓冲能给异步复制创造条件，但锁住太多会挤压主机可回收内存。

![主存中转与GPUDirect Storage直达显存的数据路径](https://docs.nvidia.com/gpudirect-storage/design-guide/_images/comparing-gds-storage-paths2.png)

NVIDIA设计指南原图 · 主存中转与GPUDirect Storage直达显存的数据路径　[看原图](https://docs.nvidia.com/gpudirect-storage/design-guide/_images/comparing-gds-storage-paths2.png) · [出处](https://docs.nvidia.com/gpudirect-storage/design-guide/gpudirect-storage-benefits.html)

看左图的红色箭头，先找到System Memory，再看回到GPU的方向。右图在兼容的配置下把目标直接设为GPU内存。两侧底部都写有NVMe和NIC。前者可以是本地盘，后者可以接收远端存储送来的数据。图中简化掉了软件中的缓存、对齐和注册细节，箭头条数不能直接当成性能倍数。

## 第二条路，让设备能寻址一块显存

把一块GPU内存的数值地址抄给SSD并不够。进程看见的是自己地址空间里的指针。设备发起DMA需要一份在这次传输期间有效、权限和范围明确的地址映射。驱动与运行库负责协调，把文件端的请求和设备端可以访问的内存联系起来。请求完成前若擅自复用缓冲，下一层的权重就可能盖住当前层。

![cuFile用户库、VFS、存储驱动与网卡之间的调用](https://docs.nvidia.com/gpudirect-storage/overview-guide/_images/arch-overview.png)

NVIDIA架构原图 · cuFile用户库、VFS、存储驱动与网卡之间的调用　[看原图](https://docs.nvidia.com/gpudirect-storage/overview-guide/_images/arch-overview.png) · [出处](https://docs.nvidia.com/gpudirect-storage/overview-guide/software-architecture.html)

从上面的Application读到cuFile用户库，再往下看VFS和两种设备驱动。图展示了使用nvidia-fs内核模块的一类实现。右下角还画了远端存储使用的网卡。近年的某些NVMe环境也能走内核PCI P2PDMA路径，因此不能单凭有没有加载一个模块判断系统能力。应以[相应版本的NVMe排查指南](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/nvme-p2pdma-troubleshooting.html)和本机诊断为准。

|阶段|应用交给库什么|这一步完成后能做什么|
|---|---|---|
|准备|打开已核实的文件，申请本设备上的缓冲|检查返回值和实际可用空间|
|登记文件|通过cuFileHandleRegister交给库一个文件描述符|让库识别文件系统及可用路径|
|登记缓冲|对将反复使用的设备内存按需调用cuFileBufRegister|复用映射，避免每次重复准备|
|提交|把句柄、设备指针、长度、文件偏移和缓冲偏移交给cuFileRead|同步调用返回后检查实际完成字节，短读要处理|
|交付|确认覆盖完整目标范围，异步路径还须等待对应完成条件|再让后续转换或计算消费这块数据|
|收尾|等待在途请求结束，注销用过的注册和文件句柄，再释放资源|防止后续进程遇到残留占用|

显式登记缓冲是可选的。短命缓冲可能得不偿失。未登记的缓冲或未对齐的区间可能触发库内额外暂存。即使数据没有经过主存，也可能先进入另一块GPU缓冲，再复制到最终地址。参见[NVIDIA的cuFile使用建议](https://docs.nvidia.com/gpudirect-storage/best-practices-guide/api-usage.html)。

### 一个差8字节的例子

假设当前路径希望文件偏移、长度和目标缓冲位置都按4KiB对齐，目标显存也已对齐。第一份文件的8字节长度字段后面是4,088字节的头，数据从4,096处开始。第二份文件的头本身占4,096字节，数据从4,104处开始。读相同的1GiB，第二份一开始就偏了8字节。

遇到这种文件，可以先阅读小头部，再按库和文件系统允许的方式处理首尾，主体选择对齐的读取范围。不要直接把偏移向下取整后就把第一个字节当权重。前面多读的8字节若未跳过，读完也可能得到一整块错误参数。具体对齐约束、是否使用内部缓冲、能否回退，都随文件系统、驱动和调用方式而变。`O_DIRECT`只约束文件I/O路径，单独打开它不能把目标从主存换成GPU。

## 同一台机器上，为什么有的卡先装好

![A100参考系统中NVMe、网卡与八张GPU的PCIe连接](https://docs.nvidia.com/gpudirect-storage/design-guide/_images/sample-topology-for-half-a-system2.png)

NVIDIA设计指南原图 · A100参考系统中NVMe、网卡与八张GPU的PCIe连接　[看原图](https://docs.nvidia.com/gpudirect-storage/design-guide/_images/sample-topology-for-half-a-system2.png) · [出处](https://docs.nvidia.com/gpudirect-storage/design-guide/gpudirect-storage-benefits.html)

先沿最左侧的NVMe向上找到PCIe交换芯片，再沿同一分支向下找GPU底板。换到最右侧的盘后，仍把数据交给刚才那张卡，路径可能需要经过更高层的桥。八张卡之间有NVSwitch，并不保证每块盘到每张卡也走同一条近路。

这是厂家给出的A100参考拓扑。H机即便显存更大，也可能只有部分卡靠近存储网卡。两机各做一份映射，先在获准环境只读核对下面几项。工具未安装或权限不足时标为未确认，保留原有配置。

```bash
nvidia-smi topo -m
lspci -D -t
lsblk -o NAME,TYPE,SIZE,TRAN
findmnt -T . -o FSTYPE,OPTIONS
command -v gdscheck && gdscheck -p
```

在目标文件所在目录执行`findmnt`。远程挂载还要查实际使用的客户端接口。`gdscheck`若未加入命令搜索路径，应从现场CUDA工具包的GDS目录定位。同一目录下有多个版本时，记下应用实际加载的库。原始输出可能暴露内部标识，练习表中只写两端代称、路径类型和相对位置。

|文件在哪|正常数据的最后一段|怎样判断|
|---|---|---|
|A机本地NVMe|本地控制器到A机显存|核对本地盘及目标GPU所在PCIe分支|
|H机经受支持的远端存储挂载读|远端服务端读取，数据到H机存储网卡，再交给H机GPU|分别确认远端存储、客户端文件系统、传输路径与GPU映射|
|普通网络客户端先下载到主机|主存或本地缓存再到GPU|查下载阶段与加载阶段，不能把总耗时全记成GDS耗时|
|两个训练进程交换梯度|一端显存经通信设备送往另一端显存|这是集合通信问题，回到[跨机显存传输](../06-智算硬件与系统架构/09-智算网络与RDMA/03-网卡怎样直接读写GPU显存.md)|

## 怎样验证一次读取真正走过哪里

先在小文件上核对目标字节，逐步增大到模型片段。对照时固定文件版本、读量、偏移、并发、设备和缓存状态。先测主存中转，再测同一位置的cuFile路径，然后只换目标GPU。每轮结束要等设备上的数据可用，再停止计时。

1. 用工具报告确认平台支持哪些路径。这一步只说明具备条件。
2. 在同一加载进程的采样窗口中看[cuFile统计字段](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/user-space-counters-in-gpudirect-storage.html)。记录Read.n、Read.posix、Read.unalign、Read.error和传输量的前后差。不同版本支持的字段和统计开关可能不同。
3. 将这些数字与目标张量校验、主机到设备复制记录、设备读量和应用总耗时对齐。只看到POSIX调用不能断言全部数据都在主存中转，混合路径可能同时出现多类计数。没有统计也不能填零。

假设本机要接收192GiB，存储最多持续交付8GiB/s，主机到GPU的实测聚合复制能力暂按24GiB/s算。完全串行需要24秒读、8秒复制。若双缓冲已经让两段充分重叠，大块稳态的理想下限接近24秒，另有首尾等待。此时消除主存中转有机会释放主存带宽，却不会让只能每秒读8GiB的后端突然快一倍。

**复盘。** 若A机近端GPU改善、远端GPU反而更慢，先检查PCIe拓扑和路径回退。若两机一起读时所有GPU都慢，去看共享存储出口。下节从一个文件的头部开始，算出究竟该把哪一段交给哪张卡。
