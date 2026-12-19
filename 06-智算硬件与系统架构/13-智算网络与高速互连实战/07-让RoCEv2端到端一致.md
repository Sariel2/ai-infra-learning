# 让RoCEv2端到端一致

沿用[从GPU找到物理网口](05-从GPU找到物理网口.md)里的例子。A机有8张A100，H机有8张H200，选中的两个计算口接在同一台叶交换机的7号和9号口。这次假设两端工作在以太网模式，网卡支持RoCEv2。单对传输顺利，一起传梯度却时快时慢。交换机管理员说“训练走优先级3”，应用同事说“已经填了26”。这两个数能对上吗？

**先问26填在了哪个字段里。** 如果填的是六位的差分服务代码点DSCP，按本节的映射，确实该走优先级3。若一个接口要求填写整个八位字节，却直接写入十进制26，线上读出的DSCP就可能是6，数据走的队列也变了。先把一条流从发送网卡追到接收网卡，再沿相反方向看拥塞通知，才能找出哪里分错了类。

## 第一步，分清哪一种流量已经通了

![RoCEv1与RoCEv2的协议分层和应用接口](https://networking-docs.nvidia.com/doca/__attachments/a_ffd76adeea580b4b8cc634912ef0e5279bf848c0217dc87a50cefb6c4a16dfc2/roce-protocol-stack.png?cb=3caef5eb13ac498c5cd5908f03b009b2)

英伟达DOCA手册原图 · RoCEv1与RoCEv2的协议分层和应用接口　[看原图](https://networking-docs.nvidia.com/doca/__attachments/a_ffd76adeea580b4b8cc634912ef0e5279bf848c0217dc87a50cefb6c4a16dfc2/roce-protocol-stack.png?cb=3caef5eb13ac498c5cd5908f03b009b2) · [出处](https://networking-docs.nvidia.com/doca/archive/3-6-0/rdma-over-converged-ethernet)

读原图时先遮住上半部。左边的传输报文直接交给以太网，右边多了一层UDP和IP。再揭开上半部，两边的应用都可以用verbs接口向网卡提交工作。服务启动时用普通TCP交换控制信息，和随后由网卡执行远程写，可以走不同的网口。

|已经观察到的事|这一条路径需要什么|还没证明什么|
|---|---|---|
|两个进程能用普通TCP交换连接参数|所选IP和TCP端口可达|梯度会选哪块网卡、该口是否支持RDMA|
|RoCEv1能在这两个端口间传送|二层连通，能转发以太类型`0x8915`的帧|跨网段能否路由，RoCEv2所需的UDP流量是否放行|
|RoCEv2单对远程写成功|两端选用v2，路径能转发相应的UDP/IP报文，目的UDP端口为4791|并发后是否进了正确的队列，是否按设计反馈拥塞|

RoCEv2可以经过IP路由器。以可靠连接QP为例，网卡里的RDMA传输机制负责确认和重试，UDP本身不提供这层保证。重试有上限，丢包仍然可能拖长训练步骤，甚至让操作失败。[报文原理课](../09-智算网络与RDMA/06-RoCEv2怎样把远程写装进以太网.md)逐层拆过一包数据。现在先把它送到正确的以太网接口。

## 第二步，用地址、版本和网口找出本机该选的那一行

本例采用同一个二层网络，两端都通过带标签的VLAN 120收发训练流量。VLAN标签里的编号决定帧属于哪个二层网络。假定A机在物理接口`ens1f0`上建了VLAN接口`ens1f0.120`，并把训练地址配在后者。直接查物理口上的IP，可能看不到这个地址。

两端分别在作业实际使用的网络命名空间里查，按本机现有值替换设备、端口和接口名。以下都是只读查询。示例不要求新建接口、修改MTU或安装软件。原始地址、GID和设备标识留在实验环境。

```bash
hca=mlx5_0
port=1
nic=ens1f0
iface=ens1f0.120
base="/sys/class/infiniband/$hca/ports/$port"
cat "$base/link_layer"
ip -d link show dev "$nic"
ip -d link show dev "$iface"
ip -brief address show dev "$iface"
ibv_devinfo -d "$hca" -i "$port"
```

查`ip -d link`返回的父接口和`vlan id`，接口名带有120不保证它实际使用120。再找出全局标识GID。网卡端口的GID表里每一行都有一份标识，Linux还给出关联的网络接口和类型。把同一编号的三份文件放在一起读，才能知道这个GID走哪条路。

```bash
for path in "$base"/gids/*
do
  idx=${path##*/}
  dev=$(cat "$base/gid_attrs/ndevs/$idx") || continue
  [ "$dev" = "$iface" ] || continue
  printf '%s %s ' "$idx" "$dev"
  cat "$base/gid_attrs/types/$idx"
  cat "$path"
done
```

上段只列出关联到目标接口的行，部分未使用的索引可能读不到关联接口。若没有匹配结果，先核对命名空间、设备名、地址和读取权限，再看驱动是否暴露这些属性。可以在现场去掉按`iface`筛选的那行检查其他归属。根据[英伟达GID表说明](https://networking-docs.nvidia.com/doca/archive/3-6-0/rdma-over-converged-ethernet)，同一地址可以同时有v1和v2表项。IPv4地址也可以用IPv4映射的IPv6形式出现在GID中。下面把真实地址换成代号。

|机器|本地索引|对应地址和接口|类型|按本例判断|
|---|---|---|---|---|
|A|2|A训练地址，VLAN 120|v1|地址对，版本不对|
|A|3|A训练地址，VLAN 120|v2|符合本端要求|
|H|3|H存储地址，另一个接口|v2|版本对，路径不对|
|H|7|H训练地址，VLAN 120|v2|符合本端要求|

所以两端可以分别使用3和7。使用自动选路的通信库时，核对最终选择即可，别把这两个教学行号写成固定配置。接口、地址或容器网络一变，表项就要重查。

接着在A端查询去往H训练地址的路由，H端反过来做。下段交互输入同一地址族的两个纯IP地址，不含前缀长度。先让内核自己选源地址，再带上作业指定的源地址查一次。

```bash
read -r -p '本端训练地址 ' src
read -r -p '对端训练地址 ' dst
ip route get "$dst"
ip route get "$dst" from "$src"
ip neigh show dev "$iface"
```

看`dev`、源地址和下一跳。若第一条选到管理网，第二条才选到训练网，就得核对作业究竟有没有绑定训练地址。若跨网段，邻居表里通常找的是下一跳网关。同一子网才通常找对端本身。邻居项也会老化，空表无法单独说明断网。[路由查询](https://raw.githubusercontent.com/iproute2/iproute2/main/man/man8/ip-route.8.in)给出内核按所给条件的选择，实际QP仍要查通信库的记录。

## 第三步，沿路核对包到底装不装得下

|在哪儿读|教学目标|为什么不能只抄一个数|
|---|---|---|
|两端物理口和VLAN接口|本例IP MTU均为9000字节|父接口、子接口和中间转发路径都得支持目标包长|
|交换机两端口及中间每一跳|允许目标IP包加上所需二层封装|设备显示的上限可能按二层帧或三层包计算，需核对标签、帧校验和隧道开销|
|RDMA端口和实际QP|本例希望每个数据包能带4096字节RDMA有效载荷|设备的`max_mtu`、当前`active_mtu`和QP所选路径MTU回答三个问题|

假设只算一个普通IPv4的RoCEv2远程写首包，没有IP选项和隧道。有效数据4096字节，加上IPv4头20、UDP头8、基本传输头12、远程写扩展头16和ICRC校验4，IP包就有4156字节。某一跳即使能放过4096字节的IP包，也未必能放过这个首包。若两端的小消息正常、大消息失败，先检查这条路径中最小的限制和丢弃计数，再决定是否需要在隔离实验里用更小的QP路径MTU做对照。不能单凭一次小包成功就扩大到十六卡。

## 第四步，把应用写出的数字一路对到交换机队列

下表借用[Cumulus Linux 5.14的RoCE端口示例](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-514/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/)设计一套教学配置。采用有PFC的lossless模式。两台机器的网卡型号、交换机系统和现场服务质量策略仍需另查，其他设备可以使用不同的编号。

|沿途检查点|A发给H的训练数据|H送回A的拥塞通知包CNP|
|---|---|---|
|线上IP头的DSCP|26|48|
|本例带标签的帧，若采用PCP映射|PCP 3|PCP 6|
|交换机按信任规则分类后的内部优先级|3|6|
|本地出口流量类别TC及调度|TC3，按权重轮转|TC6，严格优先，尽快送回降速通知|
|暂停与拥塞策略|优先级3按设计收发PFC，数据队列启用ECN标记|本例不把通知包放进会因优先级3暂停的队列|

这几列数字各有自己的位置。DSCP在IP头里，占高6位。显式拥塞通知ECN占同一字节的低2位。优先级代码点PCP在VLAN标签里，占3位，没有标签的帧就没有这一项。交换机要根据入口的信任策略决定用哪个字段分类。跨过一个三层边界，二层标签可能被重建，IP头的DSCP也可能被策略改写。要在每一跳检查实际输入和输出。

TC在这里指设备内部的流量类别，决定报文由哪组队列排队、怎样获得发送机会。应用参数里写的IP Traffic Class却可能指完整的八位字节。**只看两处都写着TC，很容易把队列编号填进报文头。**

|如果线上读到的完整字节是|高6位的DSCP|低2位的ECN|怎样解释|
|---|---|---|---|
|26|6|二进制10|把完整字节除以4取整数部分，结果偏离计划中的26|
|104|26|二进制00|分类符合计划，但按这个报文头看，发送方未声明支持ECN|
|106|26|二进制10|本例声明支持ECN，尚未收到拥塞标记|
|107|26|二进制11|仍属同一类别，已被标记为遇到拥塞|

这些数用于读报文。具体参数可能只接收DSCP，或由网卡自己设置ECN位。先查工具和驱动语义，不能直接把106套到每台机器上。尤其要小心一个会掩盖错误的情况，入口只信任PCP，标签上的3正好正确。换到按DSCP分类的下一跳，才会暴露完整字节误填26的问题。

## 第五步，对照主机和交换机的实际配置

在两端宿主机上重新确认物理接口名和RDMA端口路径。若从容器切回宿主机，按宿主机的设备名重新设置上文的`nic`和`base`。对支持`mlnx_qos`的NVIDIA网卡，使用[只带接口名的查询](https://networking-docs.nvidia.com/mlnxenswum/587061lts/quality-of-service-qos)。先看由固件还是操作系统负责与邻居交换服务质量配置，这项机制叫DCBX。再看当前信任PCP还是DSCP、DSCP映射到哪个优先级、优先级进了哪个TC，以及PFC启用位。声明了一个目标配置和当前网卡实际采用它，是两份证据。

```bash
mlnx_qos -i "$nic"
ethtool -S "$nic" | grep -E 'prio[0-7].*(pause|bytes)|discard|drop'
for name in np_ecn_marked_roce_packets np_cnp_sent rp_cnp_handled
do
  printf '%s ' "$name"
  cat "$base/hw_counters/$name"
done
```

不同驱动暴露的硬件统计可能放在端口下，也可能只有设备级汇总。若找不到字段，标为未观测。不要把汇总计数归到某一个口，也别把读取失败记成零。

由有权限的人员在本例Cumulus Linux 5.14交换机上读取7号和9号口。先确认实际端口名，再查全局策略、端口生效状态和计数。若中间还经过其他交换机，每台都要按真实的入、出端口重复检查。下面的`bridge`适用于Linux网桥，纯路由端口另核对路由接口。

```bash
nv show qos roce
for swp in swp7 swp9
do
  nv show interface "$swp"
  bridge vlan show dev "$swp"
  nv show interface "$swp" qos roce status
  nv show interface "$swp" qos roce counters
done
```

先查两个端口是否都允许VLAN 120，本例两端都发送带标签的帧，回程也要保留相应标签。再看[端口状态和计数](https://docs.nvidia.com/networking-ethernet-software/nvue-reference/Show-Commands/QoS/)里的运行值，沿`trust-mode`找到采用的字段，沿`switch-prio`找到`traffic-class`，再看ECN启用的TC和PFC的优先级、收发开关。全局策略正确，某个入口仍可能单独配置了另一套规则。若平台只提供RoCE汇总，还需按该系统的队列统计核对实际流量落点。

**PFC一定要开吗？** 先看选用的设计。上述lossless方案要求逐跳核实优先级3的流控和缓冲预留。Cumulus也提供有ECN、无PFC的lossy方案。这类部署要验证网卡和工作负载能容忍预期的丢包、重试和尾延迟。一个按lossless设计的中间端口漏开PFC，和全网经过验证的lossy方案有不同后果。不要为了让配置表看起来一致就给所有优先级开启暂停。

## 第六步，用一次并发变慢还原反馈方向

![同一交换端口的流量、暂停发送、暂停接收和ECN统计](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_16.png)

思科AI与机器学习数据中心网络白皮书图16 · 同一交换端口的流量、暂停发送、暂停接收和ECN统计　[看原图](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_16.png) · [出处](https://www.cisco.com/c/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.html)

图中是思科平台对同一接口的统计。看曲线右端，PFC Transmit上升、PFC Receive下降，两条曲线可以朝相反的方向走。**发送暂停说明本站在请求邻居等一等，收到暂停说明邻居在请求本站等一等。** 图上不能直接读出A、H两机的状态。借这两个方向，推演一次A发H收的实验。

假设在同一段十秒窗口里观察到下表增量。先用单对作为对照，再看并发组。样本只用于练习读数，现场还要排除同一端口上的其他业务和采样刷新延迟。

|顺序|教学观测|这项证据能说明什么|
|---|---|---|
|1|A侧接入口7收到训练数据，H侧出口9的TC3出现积压并开始标记|数据确实经过目标队列，交换机开始给可标记的包设置拥塞标记|
|2|H端`np_ecn_marked_roce_packets`增加600，`np_cnp_sent`增加40|H端看见了标记，也发出了通知。通知可以限频，两项不必相等|
|3|A端`rp_cnp_handled`增加40|发送端网卡处理了通知。降了多少速还要对照该流发送速率和策略|
|4|交换机7号口向A发送优先级3暂停，A端`rx_prio3_pause`也增加|入口压力已经需要逐跳暂停，去查暂停时长以及下游哪个出口来不及发|

第2、3行描述[DCQCN](https://networking-docs.nvidia.com/doca/archive/3-6-0/dcqcn-cc-algorithm)的一次反馈。接收网卡发通知，发送网卡对相关流降速，后续再逐渐恢复。第4行是[相邻设备间的PFC](../09-智算网络与RDMA/08-PFC怎样让上一跳暂停.md)，发生时间可能早于第3行。计数定义可对照[网卡拥塞统计](https://networking-docs.nvidia.com/doca/archive/3-1-0-core-update/doca-telemetry-service-guide)和[Linux暂停计数](https://docs.kernel.org/networking/device_drivers/ethernet/mellanox/mlx5/counters.html)。

现在只改一项观察结果。H端发出了40个CNP，A端处理数却没有增长。先排除采样窗口和统计粒度不一致，再从9号口沿回程查CNP是否进了预期的TC6、是否被丢弃或改写、A端是否启用相应的拥塞响应。只盯着数据出口9调大缓冲，解释不了这些通知去了哪里。

## 复验和回退

回到开头的26。若发送端实际发出的完整字节确实是26，入口又按DSCP分类，就先核对这一条流是否进了其他队列。证据一致后，在隔离实验中只调整这个应用字段的编码方式，保存原值，按相同的端口、方向、消息大小和并发度重新建连。比较目标队列字节增量、重试和训练步骤尾延迟。改完后报文分类正确，尾延迟仍高，就继续查出口争用和回程反馈。

若待修复的是共用交换机或主机的服务质量策略，先保存两端及沿途设备的已生效配置、管理方式和可恢复版本。由网络管理方按变更窗口处理。出现额外丢弃、持续暂停、其他业务延迟恶化或连接中断就停止实验，按原管理方式恢复本次变动的配置，再复查双向连通和原来的计数趋势。缺少恢复条件时只做查询。

最后把A发H收换成H发A收。两边都核对通过，再逐对增加训练流量。若只知道两端配置，看不到交换机队列，验收记录就写到“两端选择符合预期，沿途分类待核实”。下一节用[一对端口的带宽与延迟实验](08-实测一对端口的带宽与延迟.md)把这里选定的网卡、端口和GID逐项带进测试。
