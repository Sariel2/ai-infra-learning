# MIG怎样切分一张GPU

八卡A100服务器上还能申请14个`nvidia.com/gpu`。一份联合训练要求A机和H机分别提供八张整卡。14大于8，可以提交给这台A机吗？

先弄清楚14的单位。假设另一组实验把A机的每张物理卡都划成七个小实例，已有42个实例被分配，剩下14个。要是训练程序的每个进程都需要一整张卡，再多空闲小实例也解决不了问题。下面单独推演这个场景。原来的十六卡训练仍按两台机器都提供独占整卡来算。

## 先拆开计算和显存

多实例GPU简称MIG。先回忆一个计算线程块要用什么。它需要流式多处理器SM来执行，还要经过缓存和内存控制器读写显存。若只把计算时间分给两个程序，其中一个反复发起大规模读写，另一个仍可能等很久。MIG可以在硬件上划出不同的GPU实例，让每个实例有自己分到的计算和显存资源。

![A100的显存与计算分片怎样组成不同规格](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/_images/mig-partitioning-ex6.png)

英伟达MIG用户指南图7 · A100的显存与计算分片怎样组成不同规格　[看原图](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/_images/mig-partitioning-ex6.png) · [出处](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)

看最下面一排，七个绿色小块各写着1g.5gb，右边还留着一格叉号。原图以A100 40GB为例，显存资源按八份理解，每份约5GB。计算侧按MIG模式下可划分的七份SM资源理解。一个最小实例各拿一份，七个实例用完了七份计算资源。即使还能从总容量里算出一份显存，也没有第八份计算资源来配它。

这里的`g`表示GPU实例规格中的计算切片数量。`3g.20gb`和`4g.20gb`都占这张卡一半的显存资源，却分别拿到三份和四份计算资源。若一个程序能放下模型却处理得慢，先问拿到多少计算资源。不能只按“都是20GB”给出相同预期。

## 再看一层，为什么有的名称前面还有一个c

![四份显存和四份计算资源中划出的两份计算切片](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/_images/mig-partitioning-ex5.png)

英伟达MIG用户指南图6 · 四份显存和四份计算资源中划出的两份计算切片　[看原图](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/_images/mig-partitioning-ex5.png) · [出处](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)

上面的红圈圈住四个5GB格子。下面一共有四个着色的计算格子，两个是绿色，另外两个是蓝色。中间写着`2c.4g.20gb`。从右边往左读它。

1. **GPU实例，简称GI。** 父实例的规格是`4g.20gb`，拿到四份计算切片和相应的显存、缓存及内存控制器资源。不同GI有各自分配的显存路径。
2. **计算实例，简称CI。** 从这四份计算资源中取两份组成一个CI，名字前面于是多出`2c`。同一GI里的几个CI共享父实例的显存和部分引擎。不能把两个这样的CI当成两个各自独享20GB的GI。

常见配置让一个CI用掉父GI的全部计算切片，这时可以省去前面的计算实例标识。看到一行MIG设备信息，先确认它属于哪张物理卡、哪个GI和哪个CI。按[设备命名与枚举说明](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/mig-device-names.html)，从R570所述的枚举规则看，一个CUDA进程在同一GI里至多枚举一个CI。主机列出的实例总数和单个进程实际能访问的设备数仍要分开记。

## A100和H200都能分七份，哪几份可以放在一起

![A100的计算切片位置与媒体引擎组合](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/_images/a100-profiles-v4.png)

英伟达MIG用户指南图19 · A100的计算切片位置与媒体引擎组合　[看原图](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/_images/a100-profiles-v4.png) · [出处](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)

读这一张先从左边选一行。各行代表不同配置，不能把上下两行当作同时可用的资源。第2行是4加3，第5行是3加3，第5行末尾还有灰格。回到40GB的例子，两个`3g.20gb`各用四份显存，显存切片已经全分光。即使算下来还剩一份计算资源，也无法再加一个`1g.5gb`。

![H200的实例组合与对应的硬件引擎分配](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/_images/h200-profiles-v1.png)

英伟达MIG用户指南图18 · H200的实例组合与对应的硬件引擎分配　[看原图](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/_images/h200-profiles-v1.png) · [出处](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)

用手指按住H200图中的第3行，沿着橙、蓝、粉三块读过去，能看到4、2、1三种计算规格。再看右边NVDEC一列。不同型号分给实例的视频解码资源会有差异。若业务还要解码视频，单看显存占比不足以判断。

把两个型号放进同一张表，只列这一课用得到的常见规格。A机的具体板型、显存和驱动仍需盘点。表中A100采用官方SXM4规格表的例子。

|物理卡示例|小实例|两份计算资源|三份与四份分别可选|七份计算资源|
|---|---|---|---|---|
|A100 40GB|1g.5gb|2g.10gb|3g.20gb、4g.20gb|7g.40gb|
|A100 80GB|1g.10gb|2g.20gb|3g.40gb、4g.40gb|7g.80gb|
|H200 141GB|1g.18gb|2g.35gb|3g.71gb、4g.71gb|7g.141gb|

例如H200第3行可以对照`4g.71gb`、`2g.35gb`、`1g.18gb`。这些容量写在规格名里。按名字相加、从141里减去这个和，不能用来判断还能塞下什么。不同型号还可能提供相同名字、不同资源比例的实例。支持相应配置的A100 40GB也有`1g.10gb`，它需要两份显存切片，A100 80GB上的同名规格只需要一份。

**位置也会限制组合。** 回到图7的2g一行。三格大块有规定的起点。设两个空闲的小位置分别落在第一块和第二块内部，两个位置各自的搭档都已被其他实例占用。空闲资源合计够两份，也拼不出一个允许的2g位置。实际要按该型号、驱动和当前实例布局检查可用位置。早期驱动对4加3组合还有额外限制，见[官方放置说明](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。

## 哪一层把实例变成Pod能申请的名字

在采用GPU Operator的集群里，MIG Manager可以按所选配置安排硬件实例。GFD提供配置相关标签，设备插件按策略向kubelet报告可申请的设备。`nvidia.com/mig.config`描述想使用的布局，`nvidia.com/mig.config.state`记录配置过程的状态。状态成功后仍要检查新资源清单是否已经到达节点。

|例子|节点可能呈现的资源|申请八个意味着什么|
|---|---|---|
|八张独占整卡，未启用MIG或共享|8个`nvidia.com/gpu`|八张整卡|
|八张A100 80GB都切七份同规格，采用single|56个`nvidia.com/gpu`|八个实例，可能来自少于八张物理卡|
|七张未切分，另一张A100 80GB切七份，采用mixed|7个`nvidia.com/gpu`和7个`nvidia.com/mig-1g.10gb`|整卡只有七张，不能用小实例凑足第八张|

按[GPU Operator的MIG说明](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html)，采用single切分时，同一节点上的GPU都要启用MIG并使用相同规格。mixed可以按规格发布不同的资源名。上表假设设备健康，每个GI一个CI，且没有另外叠加共享策略。

还有一种数字也会变大的情况。假如[设备插件的时间切片](https://github.com/NVIDIA/k8s-device-plugin/blob/v0.17.1/README.md)给每张整卡设置四份访问名额，八张卡可以对外报告32份。多个程序轮流使用同一张卡，共享显存，分到一份并不保证得到固定四分之一的计算时间或显存。还要核对共享名额是否单独改名，以及能否一次申请多份。

## 重新开机和联合训练各要注意什么

按照[两代GPU的模式说明](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/getting-started-with-mig.html)，A100切换MIG模式涉及GPU复位，模式可跨重启保留。H200属于Hopper，启用MIG模式本身不再要求这样的复位，模式随驱动生命周期变化。已经创建好的实例布局还需要单独恢复和核验。调整布局会影响使用设备的工作负载，不能因为无需复位就把正在训练的节点直接重切。

两张原图的P2P栏还写着No。把这个结论放回驱动版本里看。[部署条件](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/deployment-considerations.html)列出了R570下同一物理GPU内的MIG实例间P2P支持，不能由此推断不同物理卡间也具备整卡的互访能力。NCCL从2.31起提供实验性MIG支持，要求每个rank选择不同实例，CUDA驱动版本至少13.0且关闭多节点NVLink。前面[选路课](../09-智算网络与RDMA/12-NCCL怎样选通道和网卡.md)固定的2.27.7-1不在这个范围内。即使通信条件满足，也得重新核算单个实例的显存和可用带宽。

**自测。** 现在看到A机剩14个名额，H机有八张整卡，应该怎样回答开头的问题？按题设A机剩下的是小实例。作业要两台各八张独占整卡，只有H机符合这项条件。申请中若只写通用资源名和数量，系统有可能按实例满足请求，训练程序却在加载模型时才发现显存不够。提交前先把两台机器的共享模式、实例布局、资源名称和作业所需设备类型一一核对。
