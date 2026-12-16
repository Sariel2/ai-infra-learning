# NVLink怎样让一张卡访问另一张卡

[主机供数课](../07-GPU服务器整机架构/01-为什么CPU和网卡也会拖慢GPU.md)把64MiB数据从主机内存送进了一张GPU。这一次，数据已经在GPU 0的显存里。GPU 1要对它做下一步计算。有人提议先把64MiB全部复制过去，另一位同事说只要把指针传过去就行。谁需要在GPU 1上多留64MiB？谁会让每次读取都可能跨卡？

先限定场景。两张完整的GPU属于同一台服务器，同一个进程可以使用它们。源缓冲区来自GPU 0上的普通设备内存分配。接下来分别看物理连接、地址权限和执行顺序。缺少任何一项，都可能让一个看似简单的读取出错。

## 一条NVLink，里面有几个方向

![从P100到H100的四代NVLink与主机PCIe连接](https://developer-blogs.nvidia.com/wp-content/uploads/2022/08/NVLink-generations-1.png)

英伟达NVSwitch技术博客图1 · 从P100到H100的四代NVLink与主机PCIe连接　[看原图](https://developer-blogs.nvidia.com/wp-content/uploads/2022/08/NVLink-generations-1.png) · [出处](https://developer.nvidia.com/blog/?p=53977)

看每个小图上方的灰色方块。它代表主机处理器。黑线表示GPU通过PCIe连到主机。两块绿色GPU之间另有一组横线，表示NVLink。放在一起看就明白了，主机仍可通过PCIe提交工作，某些GPU之间的数据却可以走另一条路。图中只画了两块GPU，用来比较链路的演进。它没有交代一台八卡机器怎样布线。

把一条横线放大，先想一个最简单的问题。GPU 0往GPU 1发数据的同时，GPU 1能不能向回发？可以。发送和接收各用一组单向的信号通路。[英伟达在介绍早期NVLink时](https://developer.nvidia.com/blog/inside-pascal/)把其中一个方向叫Sub-Link，也写作Sublink。两个相反方向合起来才是一条双向链路。

每个方向还可以用多对导线并行传输。每一对线上的接收电路比较两根导线的电压差，借此辨认信号，所以叫差分对。两根线共同传递一路信号。这里有三种容易混淆的数量。一个方向用了几对导线，一条链路有几个方向，一张GPU又有几条链路。

[英伟达的Hopper架构说明](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)把第三代和第四代放在一起比较。第三代每个方向用四对，第四代每个方向用两对。导线对数减少了，单对传输速率却提高了。以这两代公布的规格核算，单条链路每个方向仍是25GB/s。

| 每条链路的一个方向 | 每对信号速率 | 并行差分对 | 合计 |
|---|---:|---:|---:|
| 第三代，A100示例 | 50Gb/s | 4 | 200Gb/s，即25GB/s |
| 第四代，Hopper示例 | 100Gb/s | 2 | 200Gb/s，即25GB/s |

小写b是位，大写B是字节。200除以8得到25，不能因为一对有两根线再乘2。这里沿用厂商的标称口径，实际传送应用数据还要承担协议开销。

## 64MiB除以600GB/s，哪里算错了

同一个方向有多条可用链路时，硬件可以把通信分担到多条链路上，形成聚合带宽。以[12条第三代NVLink的A100](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)为例，12×25＝300GB/s是这张卡的单向总量。接收方向另有300GB/s。规格表里的600GB/s把两个方向相加了。

假设源和目的之间确实能用满这些链路，其他任务也不争用。64MiB等于64×1024×1024＝67108864字节。按十进制每秒3000亿字节计算，只从GPU 0把这批数据发到GPU 1，传输时间下界约为223.7微秒。除以600GB/s得到的111.8微秒，相当于把返回方向也借来向前发送了。

再用[H200 SXM的900GB/s规格](https://www.nvidia.com/en-us/data-center/h200/)按第四代NVLink的双向总量折算。单向上限450GB/s，传同样64MiB的理想下界约149.1微秒。这里比较两种接口预算，未计入排队、显存读写和同步。若某对卡只连得上其中一部分链路，分母还要缩小。

![H200 NVL参考设计中1号与4号GPU的组内通信](https://developer-blogs.nvidia.com/wp-content/uploads/2024/12/pcle-optimized-2-8-5-configuration-nvlink-gpu-communication.png)

英伟达H200 NVL技术博客原图 · H200 NVL参考设计中1号与4号GPU的组内通信　[看原图](https://developer-blogs.nvidia.com/wp-content/uploads/2024/12/pcle-optimized-2-8-5-configuration-nvlink-gpu-communication.png) · [出处](https://developer.nvidia.com/blog/deploying-nvidia-h200-nvl-at-scale-with-new-enterprise-reference-architecture/)

这张图从1开始编号。找到红圈里的1号和4号卡，沿下方红箭头走，两者同属左侧四卡桥接组。再从1号看向右边的5号，下方两组绿色连接没有相接。即使两张卡型号相同，也不能拿上一段的450GB/s直接代入跨组传输。具体比较方法见[桥接组与交换网络的区别](01-桥接组与交换网络的区别.md)。

## 把指针交给另一张卡，交过去的是什么

指针给出地址。程序把这个数作为参数交给GPU 1执行的内核，GPU 0的那64MiB仍然放在原处。支持统一虚拟寻址的环境里，同一个进程可以用同一套虚拟地址表示两张卡上的分配。这个能力常写作UVA。知道一个地址属于哪块内存，与允许另一张GPU读它，仍是两个问题。

![四张GPU分别保存一块物理内存的分块地址映射](https://developer-blogs.nvidia.com/wp-content/uploads/2024/03/chunked-address-mapping.png)

英伟达WholeGraph技术博客图2 · 四张GPU分别保存一块物理内存的分块地址映射　[看原图](https://developer-blogs.nvidia.com/wp-content/uploads/2024/03/chunked-address-mapping.png) · [出处](https://developer.nvidia.com/blog/optimizing-memory-and-retrieval-for-graph-neural-networks-with-wholegraph-part-1/)

图下方只有一个红色实心块，位于GPU 0。再往上看，四个框里却都有一块红色渐变的小矩形。这是WholeGraph建立分块映射后的例子。其余GPU可以通过相应的映射访问红色数据，图上没有多出三份红色物理副本。每个框内还有黄、蓝、绿三块，各自指向别处。这里的映射由软件建立，普通程序仅仅拿到四张卡，不会自动得到这幅图的效果。

现在只保留0号和1号，假设GPU 1要直接读GPU 0。按[CUDA对等访问接口](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__PEER.html)，可以逐项审查已有程序。

1. **硬件和驱动是否支持这个方向。** `cudaDeviceCanAccessPeer(&ok, 1, 0)`中的1是发起访问的设备，0是持有内存的设备。除了检查函数返回的错误码，还要看查询结果ok。
2. **当前上下文是否已获得访问权。** 普通设备分配的例子里，程序在GPU 1作为当前设备时调用`cudaDeviceEnablePeerAccess(0, 0)`。第一个0是对端编号，第二个是标志参数。这次授权有方向性。若GPU 0也要直接读取GPU 1的内存，需要另查反向授权。
3. **地址是否仍然有效。** 源缓冲区必须保留到最后一次读取完成。两个独立进程即使使用同一台机器，也各有自己的地址空间。只把指针的数值发给另一个进程，无法代替进程间内存共享手续。

这些是读代码时的核对项。只看物理拓扑表，无法确认当前进程已经完成了第二步。内存池和显式虚拟内存映射各有自己的访问控制接口，也要按实际分配方式查。

## 直接读和先复制，分别走几趟

**直接读。** GPU 1执行加载指令，地址落在GPU 0的内存。需要向对端取数时，请求从1号发到0号，返回的大块数据从0号流向1号。发起读取的卡恰好是接收数据的卡。若只用64MiB里的少数元素，按需取数有机会少传很多数据。若读取地址非常分散，实际传输也可能超过程序用到的字节数。

**先复制。** 在GPU 1分配64MiB目的缓冲区，用`cudaMemcpyPeerAsync`等接口提交设备间复制，等复制完成后再读本卡副本。它占用额外显存，却给后面重复扫描的内核提供了本地数据。若源数据随后更新，已有副本仍是旧版本，需要另行同步更新。

假设连续做四次完整扫描，每次直接读取都没有可复用的缓存数据，源内容也不变。只算跨卡返回的有效载荷，直接读合计256MiB，先复制只需64MiB。若只读一次其中连续的1MiB，这个选择又可能倒过来。比较时应把首次复制和最后一次消费都算进去。

对等访问P2P描述的是一张设备能否直接访问另一张设备。合适的PCIe拓扑也可以支持P2P。反过来，设备间复制接口即使成功，某些条件下仍可能经主机内存中转。要判断走了哪条路，还得对照拓扑、访问能力和传输记录。

## 物理可达，为什么还会偶尔读到旧值

GPU 0的生产内核还没写完，CPU就向GPU 1提交了读取内核。两个设备各有执行队列，提交调用在CPU上先后返回，设备端的任务却可能同时运行。

[CUDA多GPU编程指南](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/03-advanced/multi-gpu-systems.html)允许一个设备的流等待另一个设备的事件。让GPU 0在写入之后，沿同一条流记录“已写完”事件。再让GPU 1的消费流用`cudaStreamWaitEvent`等待这个事件，把读取排在等待之后。采用复制方案时，复制也要等源就绪，消费还要等复制完成。

最后还有反方向的依赖。若GPU 0想用同一块内存装下一批数据，直接读方案要等GPU 1用完它。复制方案只要确认复制已经读完源数据，GPU 0就可以先复用源缓冲区。放开这一步，有时比单独加快复制更有用。

## 自测与实机核对

**两张卡同时向对方各发64MiB，能用600GB/s做分母了吗？** 在上面的A100满带宽假设下，可以用双向合计的128MiB除以600GB/s，约223.7微秒。若第二次发送要等第一次完成才开始，两个方向就没有重叠，下界约447.4微秒。

在8卡A100和8卡H200上分别选一对分配给当前作业的卡。先用[只读拓扑命令](https://docs.nvidia.com/deploy/nvidia-smi/index.html)核对路径与读写能力。

```bash
nvidia-smi topo -m
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
```

练习记录要区分谁发起、有效数据向哪边走、测的是单向还是双向。跨设备事件可以用来等待，但不能把两张卡各自记录的事件直接交给`cudaEventElapsedTime`相减。端到端计时可以在主机侧用同一时钟，等两端相关工作完成再停表。两台机器的板型、实际路径与耗时都还要现场核对。
