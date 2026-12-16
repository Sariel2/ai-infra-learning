# InfiniBand怎样逐跳传送一份梯度

接着看[从A100显存到H200显存的64MiB](04-从A100显存到H200显存的64MiB.md)。A机有8张A100，H机有8张H200。先只跟一条传输，A机GPU0把一块梯度交给H机GPU3。在路上有台交换机，它面前有十几条线。**它怎么知道该把第一包发到哪个口？如果下一台设备来不及接，又该由谁等？**

我们先假设两端的计算端口都工作在InfiniBand模式，简称IB。两端在同一个IB子网里，使用一对可靠连接队列对。例题采用普通单播，沿途不做求和。两台机器究竟用哪张网、端口怎样布线，需要分别查证。

## 从H机背面找正在接收数据的口

![DGX H200计算、存储和管理网络在后面板上的位置](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-h200/latest/_images/image6.png)

英伟达DGX H200 SuperPOD参考架构图4 · DGX H200计算、存储和管理网络在后面板上的位置　[看原图](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-h200/latest/_images/image6.png) · [出处](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-h200/latest/network-fabrics.html)

先看中间标有Compute的四个开口。图上写着Dual Port，每个位置能引出两个计算端口。再向两侧看，同样是能插线的金属开口，标的却是Storage或In-Band Management。正下方还有独立的带外管理口。

所以，即使管理网络能登录H机，也还不知道这份梯度会走哪根线。先依据作业分配找到GPU，再核对它实际使用的网卡、网卡上的物理端口和对端交换机口。[整机原图课](../07-GPU服务器整机架构/03-从整机原图找到GPU最近的网卡.md)讲了第一步。现在顺着线离开机箱。

![计算节点、叶交换机与脊交换机之间的连接](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-h200/latest/_images/image7.png)

英伟达DGX H200 SuperPOD参考架构图5 · 计算节点、叶交换机与脊交换机之间的连接　[看原图](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-h200/latest/_images/image7.png) · [出处](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-h200/latest/network-fabrics.html)

沿左下方H200-001上面的一根橙线走到Leaf-01-01。再找H200-032通到同一台叶交换机的线。若两端使用这两个口，包从一个入口进，选另一个出口，就能去对端。若目标换到右边H200-097所在的另一组，左边这台叶交换机没有直达那台主机的下行线。沿红线上行到一台脊交换机，再转到右边的叶交换机，才接上最后的橙线。

图中的每台服务器都可以从不同端口接入网络。图例里橙线代表一条400Gb/s链路，红线代表两条400Gb/s链路。一条红线不意味着单个流会同时用上两条链路。这是全H200参考系统，下面把跨组的走法借给A机和H机，用一个200Gb/s出口算例练习。别把图上的设备数量、速率代入实际机器。

## 训练开始前，谁给三台交换机准备了路

假设把两端接到不同的叶交换机。为了便于逐跳检查，这趟先用静态转发，路上依次经过发端叶交换机、一台脊交换机和收端叶交换机。

IB子网有一个负责管理的角色，叫子网管理器（Subnet Manager，SM）。它发现端口和连接关系，为端口分配本地标识LID，计算路径并配置交换机。这里的SM和GPU内部执行指令的流式多处理器恰好同名。英伟达的[子网管理器手册](https://networking-docs.nvidia.com/mlnxosum/3126200lts/subnet-manager)列出了路由、分区和服务质量等职责。

先只给H机这个目的端口记一个代号“目的H”。每台交换机都有自己的转发表。表里能查到同一个目的，查出来的却是各自的本地出口。

|设备|包从哪里来|按目的H查到的本机出口|
|---|---|---|
|发端叶交换机|接A机的线|通向所选脊交换机的上行口|
|脊交换机|接发端叶交换机的线|通向收端叶交换机的下行口|
|收端叶交换机|接脊交换机的线|直达H机所选端口的下行口|

训练中每个普通数据包都可以由交换芯片按配置转发，无需把用户数据交给SM再算一遍路线。开启自适应路由的平台还可能在多条可用路径中选择出口。静态表适合解释路怎么通，现场要区分[静态与自适应路由](https://networking-docs.nvidia.com/ibdiagnetutilityum/2240/routing-validation)，不能从一张接线图推断每个包的实际走法。

## 拆开第一包，分清三个目的地

假设A端网卡已经从GPU取回最前面4096字节。它还得在前面加一组字段。沿着接收时的逻辑顺序读，先找机器上的端口，再找连接，最后找内存。

|这一步要解决的问题|看哪个字段|谁主要用它|
|---|---|---|
|从当前交换机走哪个口|本地路由头LRH中的目的LID|子网内的交换机|
|这属于H端哪条连接|基本传输头BTH中的目的队列对编号|H端网卡|
|这次写从H端的什么位置开始|首包RDMA扩展传输头RETH中的远端地址、访问键和总长度|H端网卡核对登记区和访问权限|

本例在同一子网内使用本地路由，不带可选的全局路由头。交换机选出口时不需要知道“GPU3”，也不需要理解模型有多少层。H端网卡按连接状态和登记信息处理数据，设备内存能否直接写入再由[显存映射与同步条件](03-网卡怎样直接读写GPU显存.md)决定。

假如一个包在途出了差错怎么办？传统IB包有两种循环冗余校验。逐跳校验VCRC检查这一段传来的包。下一段可能要改写部分字段，转发时重新计算。端到端校验ICRC让两端按约定检查传输中应保持不变的内容。可靠连接还用包序号、确认和重试维护传输顺序。重试也有边界，耗尽后要处理失败。校验与确认都无法证明H200已经用完了这份梯度。参见[Mellanox的IB架构白皮书第14至16页](https://network.nvidia.com/sites/default/files/related-docs/whitepapers/IB_Intro_WP_180.pdf#page=14)。

## 一根线上的包，为什么有的能走，有的要等

![同一组服务器在IB子网上承载多种通信](https://networking-docs.nvidia.com/mlnxofedswum/__attachments/a_d4bc15d330ead8c6aa30fb992a72da1d804ccc67faab4497b8343ffabbf1154f/image2019-2-28_12-25-37.png?cb=eaa272fd5e461f48355a83b1508efcb8)

英伟达MLNX_OFED服务质量指南原图 · 同一组服务器在IB子网上承载多种通信　[看原图](https://networking-docs.nvidia.com/mlnxofedswum/__attachments/a_d4bc15d330ead8c6aa30fb992a72da1d804ccc67faab4497b8343ffabbf1154f/image2019-2-28_12-25-37.png?cb=eaa272fd5e461f48355a83b1508efcb8) · [出处](https://networking-docs.nvidia.com/mlnxofedswum/24040660/qos-quality-of-service)

从顶部任一台服务器往下看，先是一段黑色连接，接着分出指向IPC、Storage和Net.的不同颜色。图中画的是业务共用连接，颜色没有给出实际端口号或队列号。现在假设存储流量所去的下游已经挤满，梯度流量还有路可走。怎样让两种包有机会分别前进？

**第一步，给包标出服务级别。** 本地路由头里的SL表示服务级别。它随包穿过这个子网。可以通过策略给两类业务分配不同的SL。只看到两个不同的数字，还不能认为资源已经分开。

**第二步，给这一跳选虚拟通道。** 一条物理链路可以承载多条虚拟通道VL。交换机可根据入口、出口和SL查表，决定下一跳用哪条VL。同一个SL经过两台交换机，先映射到VL1，再映射到VL0也是可能的。两种SL也可能在某个出口映射到同一条VL。经典IB最多有15条数据VL，VL15留给子网管理，具体启用多少要看设备与配置。

**第三步，确认下一跳有接收空间。** 在采用逐跳信用流控的数据VL上，接收方通告能容纳的数据量。发送方考虑已经发走的数据，确认余量足够容纳下一包，才可以发。接收方腾出空间后更新信用。这里说的接收方是紧邻的下一台设备。A机网卡只需跟直连的叶交换机交换这种信息。

**第四步，轮到谁用这根线。** 几条VL都有包、有信用时，端口还要仲裁，按优先级和权重等规则选出接下来发送的包。给业务分出多条VL可以减少彼此阻塞，但大家仍然分同一条线的带宽。映射和仲裁规则见[英伟达IB服务质量指南](https://networking-docs.nvidia.com/mlnxofedswum/24040660/qos-quality-of-service)。

## 如果H机收得慢，A机为什么也停了

假设几股流量同时汇向收端叶交换机的一个200Gb/s出口。它每微秒最多送出25,000字节。若连续10微秒合计每微秒流入40,000字节，忽略开销、暂停和丢弃，积压就会增加150,000字节，约146.5KiB。

一开始，收端叶交换机还能靠缓存接着收。它腾出空间的速度跟不上流入，给脊交换机的可用信用逐渐不足。脊交换机发不下去，自己也开始积压。时间够长，等待可以一直传回A机。其他流若共用受阻的队列或缓存，也可能受牵连。这就是为什么A端观察到发送等待，还要往下游继续查。

有些IB网络还启用端到端拥塞控制。经典机制里，交换机能给受拥塞影响的包做前向标记FECN，目的端通过反向通知BECN把消息传回去，源端据此拉大发包间隔。这里调的是源端持续注入网络的速率。逐跳信用管的是眼前这一包能否交给邻居。两种机制可以同时起作用，具体实现与开关要核对现场。参见[IEEE 802.1公开技术资料第10页](https://www.ieee802.org/1/files/public/docs2006/new-cm-capabilities-of-various-fabrics-0106.pdf#page=10)。

## 自测，看到发送等待就能定位故障吗

假设八对设备同时通信时，A端一个口的XmitWait增量明显变大，重传却没有明显变化。能断定是H机网卡太慢吗？

还不能。[英伟达端口计数器定义](https://networking-docs.nvidia.com/ufmsdnappswum/4101/infiniband-port-counters)中，这个计数统计有数据待发却因信用不足或没有获得仲裁而整个计时单位都没发出数据的情况。先确认观察的是作业实际使用的端口，再沿前面的三跳比较同一时间段的出口流量、等待和队列。还要确认同一物理口上有没有其他VL在发送。若只有多对并发时同一上行出现积压，先查这些流为何共用了它。单看发端的一个累计值，分不清这些原因。

下一课让两台服务器改走[RoCEv2以太网](06-RoCEv2怎样把远程写装进以太网.md)。保留同一条远程写，看看包头换了哪些字段，哪些仍然由两端网卡处理。
