# 八张卡上的NVSwitch怎样分担流量

把[上一节的64MiB](04-NVLink怎样让一张卡访问另一张卡.md)保留下来，改成八张GPU同时工作。第一轮，0到3号各给4到7号中的一张发64MiB。第二轮，0到3号全都发给7号，每张仍发64MiB。两轮都是四个发送方，总计256MiB。假设卡间可以任意互访，第二轮为什么仍可能慢很多？

先别急着比较交换芯片的总带宽。把7号卡单独圈出来。第一轮穿过这个圈的是64MiB，第二轮要穿过的是256MiB。**任意两张卡都有路，不代表所有发送方都能独占同一个接收端。**

## 六颗交换芯片怎样接八张卡

![从DGX-1到DGX H100的四种机内GPU互连](https://developer-blogs.nvidia.com/wp-content/uploads/2022/08/NVLink-all-to-all-connectivity-1.png)

英伟达NVSwitch技术博客图2 · 从DGX-1到DGX H100的四种机内GPU互连　[看原图](https://developer-blogs.nvidia.com/wp-content/uploads/2022/08/NVLink-all-to-all-connectivity-1.png) · [出处](https://developer.nvidia.com/blog/?p=53977)

把图放大，只看2020年和2022年两列。2020年那一列，每个浅绿色方块是一张A100，深绿色长方块是NVSwitch。把手指放在最上方的A100，顺着它向右散开的线看。它可以经由不同的交换芯片到达其他GPU。再选最下面的一张，看看它能接到哪些交换芯片。

[英伟达DGX A100架构文章](https://developer.nvidia.com/blog/defining-ai-innovation-with-dgx-a100/)说明了图中线束的数量。八张A100分别连接全部六颗第二代NVSwitch。每张GPU到每颗交换芯片有两条第三代NVLink。试着从两边各数一次。

| 从哪里开始数 | 一端接了多少条 | 整块底板上的GPU到交换芯片链路 |
|---|---:|---:|
| 每张A100 | 6颗交换芯片×2条＝12条 | 8×12＝96条 |
| 每颗NVSwitch | 8张GPU×2条＝16条 | 6×16＝96条 |

两种算法数到同一批连接，不能再把它们相加。96条也只统计GPU和交换芯片之间的连接，不能据此认定每颗交换芯片总共只有16个端口。

举个具体例子。GPU 0发给GPU 7，可以从0号到其中一颗交换芯片，再从它到7号。这条路径经过两段NVLink。传一份64MiB数据，按两段物理连接分别累计，有效载荷各记64MiB。对应用而言，7号最终只得到一份64MiB。交换芯片可以边接收边转发，不能把两段的整份传输时间机械相加。

## 四颗为什么也能接满八张卡

回到第一张图最右边。英文标注写的是DGX H100。按[Fabric Manager手册的底板说明](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html)，这款H100设计中，每张GPU连接四颗第三代NVSwitch。其中两颗各接五条第四代NVLink，另外两颗各接四条。合计5＋4＋4＋5＝18条。右边标注的网络端口也不能再算到GPU的18条里面。

![DGX H100与H200共用的GPU托盘图](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/dgx-h100-gpu-tray.png)

英伟达手册原图 · DGX H100与H200共用的GPU托盘图　[看原图](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/dgx-h100-gpu-tray.png) · [出处](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html#gpu-tray-components)

现在换成英伟达给DGX H100和H200共用的托盘图。左侧箭头标出四颗NVSwitch，中间是两列共八个GPU模组。图中的第四代说的是NVLink链路。[平台支持表](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html)把DGX H200和HGX H200列入第三代NVSwitch系统。交换芯片和链路各自计代。

图里能确认交换芯片的数量和所在位置。具体到手边那台8卡H200，先要查它是SXM底板还是NVL桥接配置。即使确认是交换底板，也要用该机型的资料核对端口，不能光凭这张托盘图就给每个连接器填上5或4。8卡A100同样要先确认板型。

## 一个数据包进了交换芯片之后

![第三代NVSwitch的物理接口、端口逻辑与中央交叉开关](https://developer-blogs.nvidia.com/wp-content/uploads/2022/08/NVSwitch-chip-characteristics-1.png)

英伟达第三代NVSwitch芯片标注图3 · 第三代NVSwitch的物理接口、端口逻辑与中央交叉开关　[看原图](https://developer-blogs.nvidia.com/wp-content/uploads/2022/08/NVSwitch-chip-characteristics-1.png) · [出处](https://developer.nvidia.com/blog/?p=53977)

先找到上下两边的绿色区域。PHY表示物理接口，负责把线上的高速电信号与芯片内部能处理的数据互相转换。图上四处各标32条物理信号通路。第四代NVLink把两条这样的通路编为一组，整颗交换芯片提供64个NVLink端口。上一代A100例子里的16条是特定底板实际接到GPU上的数量，不能拿来和这里的芯片端口总数直接比较。

沿着绿色区域往里，紫色的端口逻辑负责识别和检查到达的数据、处理路由等工作。中间的XBAR叫交叉开关。可以把它理解为一组可选择的输入到输出连接。来自0号卡的数据要送往7号卡，就要把入口收到的数据转给通向7号卡的出口。与此同时，如果另一对入口和出口也有资源，另一份传输可以并行进行。

若多个入口同时要用同一个出口，出口每秒能送出的数据仍有上限。有些数据就得等。增加其他空闲出口，只有在数据可以改走那些出口并且目的端也能接收时，才有用处。

把一张A100通往六颗交换芯片的连接看成六组。每组两个方向各有两条链路的能力，单向约50GB/s。假设一次64MiB传输可以在六组间均匀拆分，每组约承担10.67MiB。这个平均数适合估算每组的压力。厂商公布的连线图没有规定这条消息的分块大小、各包走哪一颗、排队时谁先通过。没有逐链路证据时，不能把均分当成实际路由。

## 给四个发送方和一个接收方算账

还用开头两轮传输。按A100每卡单向300GB/s，以及[H200 SXM](https://www.nvidia.com/en-us/data-center/h200/)每卡双向合计900GB/s、折合单向450GB/s估算。仅考虑端口容量，假设消息彼此独立，同时开始，链路都健康，忽略固定开销。每个接收端拿自己的入站字节数除以接收上限，每个发送端也用同样方法算一次。整轮时间至少要覆盖其中最大的那个数。

| 每轮均发送四份64MiB | 最忙的发送端 | 最忙的接收端 | A100的时间下界 | H200 SXM的时间下界 |
|---|---:|---:|---:|---:|
| 0发4，1发5，2发6，3发7 | 64MiB | 64MiB | 223.7微秒 | 149.1微秒 |
| 0、1、2、3都发7 | 64MiB | 256MiB | 894.8微秒 | 596.5微秒 |

第二行以A100为例，7号要接收4×67108864字节，除以每秒3000亿字节，约894.8微秒。四个发送方加起来即使能提供每秒12000亿字节，最后仍要经过7号的接收端。这里只能说两轮的端口下界相差四倍。若第一轮也有等待，实测时间比就未必是四倍。

再把八张卡从中间分成左右各四张。假设每边的四张卡都同时向对面各发一份，且接收端一一对应。H200 SXM的四个发送端合起来，单向上限是4×450＝1800GB/s。反方向同时也有相同流量，跨过这条分界线的双向合计才是3.6TB/s。这个数衡量两组之间的交换能力。它不能用来除单张7号卡收到的256MiB。

## 如果7号只需要四份数据的和

刚才假设7号要分别保存四份不同的数据。现在改成四份形状相同的数组，只需要对应元素的和。最后交给7号的结果仍可以只有64MiB。只要能在到达7号之前先做一部分加法，进入7号的数据量就有机会下降。这时要同时考虑谁负责算、结果交给谁。

![GPU负责归约和交换芯片参与归约的两种流程](https://developer-blogs.nvidia.com/wp-content/uploads/2022/08/NVLink-SHARP-acceleration-1.png)

英伟达NVLink SHARP技术原图7 · GPU负责归约和交换芯片参与归约的两种流程　[看原图](https://developer-blogs.nvidia.com/wp-content/uploads/2022/08/NVLink-SHARP-acceleration-1.png) · [出处](https://developer.nvidia.com/blog/?p=53977)

沿左半边从上往下看，GPU接收部分结果并归约，随后把新结果发给需要它的GPU。再看右半边，第一步的求和可以交给交换芯片里的SHARP计算单元。第二步里，交换网络还能把一份输入复制到多个目标端口，这叫多播。回头看芯片图，左右两侧端口逻辑里的SHARP标记就有了具体含义。

[英伟达对NCCL中NVLS的说明](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-nvls-enable)列出了利用这类硬件做集合通信的条件。支持某种操作的交换芯片装在机器里，并不保证某次AllReduce实际选择了它。还要查通信库版本、所选算法和操作类型。若7号需要原来的四份独立数据，求和会丢掉信息，根本不能用这一招。

这也解释了为什么不能拿刚才的四对一传输直接预测[八卡归约](../../02-知识点/K09-测一次多卡通信.md)。归约算法可以把不同片段交给不同GPU处理，最后再把所需结果送给各卡。它要完成的工作已经换了。

## 能看到八张GPU，交换网络就一定就绪了吗

设备能通过PCIe被系统识别，只能说明主机找到了它们。在这里讨论的第二、第三代NVSwitch系统里，Fabric Manager负责协调交换网络的配置、路由和状态监控。应用运行时的数据包由硬件转发，无需用户态管理进程逐包搬运。

[Fabric Manager初始化说明](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)还区分了两代平台。DGX A100一类系统需要软件参与链路初始化。支持自动链路初始化的Hopper平台可以由硬件完成链路训练，也就是两端建立可工作的物理连接。GPU还要向交换网络完成注册，才能使用相关NVLink对等访问能力。看到物理链路亮起，还需要核对注册状态。

在两台机器上分开查看以下只读信息。最后一条以作业允许查看的0号卡为例，其他参与卡要分别核对。

```bash
nvidia-smi topo -m
nvidia-smi nvlink -s
nvidia-smi -q -i 0 | grep -i -A 2 Fabric
```

第一项看卡对之间的关系，第二项看各条链路的状态。第三项在支持该字段的系统上能看到注册进度。`Completed`配合`Success`才是手册中注册成功的例子。若只有`In Progress`、字段缺失或当前容器不可见，就先核实平台类型和可见范围，不能据此判定交换芯片损坏。注册成功也不会告诉你刚才那次归约采用了什么算法。

**自测。** 若四对一改成两个发送方给6号，两个给7号，每份仍为64MiB，按A100接口估算哪一端最忙？

两个接收端各收128MiB，各发送端只发64MiB。接收端决定的下界是128×1048576除以每秒3000亿字节，约447.4微秒。前提是任务允许把结果分开放。若下一步还需要把6号的数据全部搬回7号，就要把那次传输也算进去。两台八卡服务器均未进行这组测试。
