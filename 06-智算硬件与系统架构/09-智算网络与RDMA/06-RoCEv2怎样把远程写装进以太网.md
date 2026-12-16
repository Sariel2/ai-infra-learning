# RoCEv2怎样把远程写装进以太网

A机GPU0向H机GPU3送同一块64MiB梯度。上一课把两台八卡服务器接在InfiniBand网络上。这一课换个条件，假设两端选中的网卡都支持RoCEv2，端口工作在以太网模式，中间有可达的IP网络。两种场景分开推演，实际设备先确认端口模式和布线。

做过后端开发的人看到UDP，往往会追问一件事。**如果中间丢了一包，训练程序是不是得自己补发那4096字节？**

先别急着回答。沿报文从外到内找一遍，看看究竟是谁记住了包的顺序。

## 哪些东西换了，哪些还留在网卡里

![RoCEv1与RoCEv2的协议分层和应用接口](https://networking-docs.nvidia.com/doca/__attachments/a_ffd76adeea580b4b8cc634912ef0e5279bf848c0217dc87a50cefb6c4a16dfc2/roce-protocol-stack.png?cb=3caef5eb13ac498c5cd5908f03b009b2)

英伟达DOCA手册原图 · RoCEv1与RoCEv2的协议分层和应用接口　[看原图](https://networking-docs.nvidia.com/doca/__attachments/a_ffd76adeea580b4b8cc634912ef0e5279bf848c0217dc87a50cefb6c4a16dfc2/roce-protocol-stack.png?cb=3caef5eb13ac498c5cd5908f03b009b2) · [出处](https://networking-docs.nvidia.com/doca/archive/3-6-0/rdma-over-converged-ethernet)

从图中间的虚线读起。上方是应用和软件栈，它们通过verbs接口提交工作。两列最上方的蓝色块都是IBTA Transport Protocol。上节课讨论的可靠连接、包序号和远程写操作还在这一层工作。

接着分别往下读。左边的RoCEv1把带全局路由头的报文直接放到以太网里，通常要求两端在同一个二层网络。右边的RoCEv2在传输层下方放入UDP和IP，最下方仍由以太网送到相邻设备。普通IP路由器能按目的IP把它转到另一个网段。

再和[原生InfiniBand](05-InfiniBand怎样逐跳传送一份梯度.md)比较。沿途的以太网交换机不需要维护IB子网的目的LID转发表，也没有照搬上一课每条数据VL的信用。保留下来的是两端网卡之间的传输约定。底下的网络换了，排队和应对拥塞的方法也得重新看。

## 从一帧数据里分清物理端口、UDP端口和QP

![RoCEv2以太网帧中的IP、UDP、传输头、载荷和校验字段](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/roce-storage-implementation-over-nxos-vxlan-fabrics.docx/_jcr_content/renditions/roce-storage-implementation-over-nxos-vxlan-fabrics_1.jpg)

思科RoCE存储网络白皮书图2 · RoCEv2以太网帧中的IP、UDP、传输头、载荷和校验字段　[看原图](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/roce-storage-implementation-over-nxos-vxlan-fabrics.docx/_jcr_content/renditions/roce-storage-implementation-over-nxos-vxlan-fabrics_1.jpg) · [出处](https://www.cisco.com/c/en/us/td/docs/dcn/whitepapers/roce-storage-implementation-over-nxos-vxlan-fabrics.html)

这幅原图来自存储网络资料。我们借用其中的RoCEv2帧格式，数据区换成GPU产生的梯度。本题没有额外的隧道封装。图中最左端先发，沿着颜色变换依次读。

|图中位置|当前设备要解决的问题|这次怎样用|
|---|---|---|
|Ethernet L2 Header、Ether Type|这一段以太网把帧交给谁，里面是什么协议|同一子网可发给目标主机，跨网段时通常先发给下一跳网关的MAC地址|
|IP Header|最终送往哪个IP地址|三层设备查目的地址，决定下一跳|
|UDP Header|到达后怎样辨认RoCEv2|目的端口为4791，源端口还能为网络分流提供信息|
|IB BTH与扩展头|H端由哪个队列对处理，执行什么操作|网卡看目的队列对编号、操作码和包序号，再按操作解释附加字段|
|IB Payload|交付给目标区的内容是什么|这一段梯度的字节|
|ICRC、FCS|如何检查传输中的错误|ICRC按传输协议检查端到端内容，FCS检查以太网帧|

这三种编号很容易混在一起。**面板上的口**能接线，归属一台具体设备。**UDP目的端口4791**是报文里的数字，许多条连接都能用同一个值。**QP编号**让接收网卡找到本地的队列对和连接状态。它有时被误当作应用端口号，却无需对应一个监听中的UDP套接字。

假设A机有八条流，都发往H机同一个IP地址的4791。它们仍然可以分别交给八个不同的目标QP。反过来，换了一个QP也不等于换了一块网卡，更不保证经过不同的交换机上行口。

## 看首包、中间包和末包，写入位置是怎样接上的

回到[网卡执行请求的例题](02-网卡怎样执行一条远程写请求.md)。H端登记了一块80MiB的区域，A端从其中偏移8MiB处开始写。我们假设一次带立即数的远程写采用可靠连接RC，每包最多装4096字节有效数据。为了看清顺序，设第一个包序号PSN恰好是100，本例不跨序号回绕点。

|数据包|PSN|除了基本传输头还带什么|数据写到登记区内的哪个偏移|
|---|---|---|---|
|第1包|100|RETH，给出目标地址、远端访问键和本次总长度|8MiB开始|
|第2包|101|中间包省去RETH|8MiB加4096字节开始|
|第8193包|8292|仍是中间包|40MiB开始|
|第16,384包|16,483|本例末包携带4字节立即数|72MiB之前的最后4096字节|

第一包告诉H端从哪里写，总共要写多少。H端网卡为这次操作维护进度，后续包凭所属连接、操作顺序和包序号继续处理。第8193包前面已经有8192份4096字节，合计32MiB。从登记区的8MiB处再向后数32MiB，就到40MiB。[跨机路径课](04-从A100显存到H200显存的64MiB.md)说它位于32MiB，是从这次写入的起点数，两个数字用的原点不同。

末包携带第7轮通知，不会多占目标区4字节。若整次操作能塞进一个包，操作码还可以表示只有一包，头部的组合也会跟着变。想核对这个差异，可以打开[Linux v6.12软件RoCE的操作码表](https://raw.githubusercontent.com/torvalds/linux/v6.12/drivers/infiniband/sw/rxe/rxe_opcode.c)，依次查找`RDMA_WRITE_FIRST`、`RDMA_WRITE_MIDDLE`和`RDMA_WRITE_LAST_WITH_IMMEDIATE`。这里借软件实现读格式，实际硬件卸载不必经过这段内核代码。

## 为什么以太网MTU写着4096，仍装不下4096字节梯度

把图中的IP头至ICRC这一段框起来。在常见的Linux以太网接口上，配置的MTU约束这部分IP包的长度。队列对路径MTU约束的是这里面能放多少RDMA有效数据。两个数字中间还隔着一圈报头和校验字段。

假设IPv4无选项，不分片，数据按4字节对齐。先算第2包。IP头20字节，UDP头8字节，基本传输头12字节，ICRC占4字节。再加4096字节有效数据，得到4140字节。第1包还要加16字节RETH，总计4156字节。第16,384包另加4字节立即数，得到4144字节。字段大小可对照[Linux v6.12的软件RoCE头定义](https://raw.githubusercontent.com/torvalds/linux/v6.12/drivers/infiniband/sw/rxe/rxe_hdr.h)。

这解释了一个容易误判的现象。若路径只允许4096字节的IP包，连本例中间包都装不下。即使接口支持9000字节，也不能直接用64MiB除以9000来估算数据包数量。还得看两端设备和当前QP选定的路径MTU。把条件换成每包2048字节有效数据，数据包就有32,768个。换成IPv6、增加隧道或者统计整根线的开销，也要重新列出边界。

## UDP没有重传，第101号包丢了怎么办

按本例，H端收到PSN为100的首包，下一个期待101，却先看到了102。UDP层不会替应用记住这个缺口。可靠连接状态保存在两端的RDMA传输实现里。接收端能借包序号发现缺口，发送端能依据否定确认或超时等机制安排重试。到底重发多少、能否暂存乱序包，取决于实现和双方支持的能力。不能预先断言只重传101，也不用让训练进程逐个追踪这16,384个包。

可靠还有一个容易漏掉的条件。重试耗尽可能让这次操作失败，应用必须处理失败记录。即使H端已收到一部分字节，也不能把这一轮交给H200算下一步。只有按协议完成接收、确认代次并满足[显存可见性要求](03-网卡怎样直接读写GPU显存.md)，目标区才能交给消费内核。这里选的是[可靠连接服务](https://networking-docs.nvidia.com/doca/archive/3-5-0/rdma-aware-networks-programming-guide)，换一种队列对类型，可靠性承诺要重新查。

## 为什么有四条上行，八条流还会撞在一起

假设前面的叶交换机到H机所在网段有四条开销相同的路。采用等价多路径路由ECMP的设备可以根据一组报文字段计算哈希，再从可用的下一跳中选一条。常见输入包括源和目的IP、传输协议、源和目的端口。RoCEv2的UDP源端口可以给不同的流提供额外区别。若只按目的IP选路，八条流都指向同一个H端地址时，很难分开它们。

先假设普通按流哈希，路径稳定。即使八条流有八个不同的源端口，也完全可能有四条落到第一条上行，第二、三条各有两条，第四条闲着。若每条流都要发8MiB，四条上行各限200Gb/s，最忙的一条要搬32MiB，光这一段至少需要1.342毫秒。均匀分布时每条只搬16MiB，下限是0.671毫秒。两次网络总量同为64MiB，区别在最忙的出口。

这只是上行这一段的计算。假如八条流最后还要汇入同一条200Gb/s接收链路，那里仍须传完64MiB，至少2.684毫秒。即使把上行分得完全均匀，接收端的限制也没有消失。实际还可能采用其他哈希字段或动态分流策略，先看每个出口的增量再判断。

## 自测，两台服务器都填同一个GID索引就能通吗

不能。全局标识GID的索引是网卡端口本地表里的行号。同一个地址可能对应不同的RoCE版本，同一个行号在A机和H机上也可能对应不同网口。应分别核对设备、物理端口、关联的以太网接口、地址、GID类型和所选IP路径。

英伟达的[RoCE指南](https://networking-docs.nvidia.com/doca/archive/3-6-0/rdma-over-converged-ethernet)列出了GID表及其对应关系。[NCCL网络排查手册](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/networking_troubleshooting.html)还指出从2.21开始会动态选择GID索引。不能把旧环境中某个固定行号抄到两台八卡服务器上。

现在假设版本、路径和包长都核对过了。八条流单独跑都快，同时发却时快时慢。下一课从[交换机里的队列怎样变长](07-交换机里的队列怎样变长.md)开始，看积压是怎么形成的，网络又如何把这个消息传给发送方。
