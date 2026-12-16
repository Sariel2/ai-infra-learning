# 从ECN标记到DCQCN降速

交换机发现拥塞时，最知道原因的是正在排队的那个出口，最能改变后续流量的却是远处的发送网卡。两个设备可能隔着好几跳。它们怎样配合？

继续看A机八张A100和H机八张H200联合训练的一轮。A机两条流同时给H机传梯度，出口积压正在增加。假设暂时还有空间让包通过。交换机可以在将要发出的包上留个标记。包到了H机，H机网卡把消息传回A机。A机网卡据此调整接下来的发包间隔。把这三个动作分开，就能看懂ECN、CNP和DCQCN各解决哪一段问题。

## 第一个动作，交换机标记一个仍要转发的包

![两条流经过LX后，IP头的拥塞标记发生变化](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_4.jpg)

思科AI与机器学习数据中心网络白皮书图4 · 两条流经过LX后，IP头的拥塞标记发生变化　[看原图](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_4.jpg) · [出处](https://www.cisco.com/c/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.html)

沿绿色的数据包从Host A看到Host X。经过上方S1时，标签里ECN末尾是10，经过右边LX以后变成11。灰白色那条流也发生了同样的变化。先观察两位数字，原图在前面印了0x，容易让人当成完整的十六进制字节。按[IP的ECN字段定义](https://www.rfc-editor.org/rfc/rfc3168.html)，这里要读的是**两个二进制位**。

在IPv4的差分服务字段或IPv6的流量类别字段中，高6位DSCP可以用于选择服务类别，低2位用于显式拥塞通知，简称ECN。即使这8位在一起，也得分开解读。

|低两位|含义|这一跳能读出什么|
|---|---|---|
|00|Not-ECT|发送方未声明支持这种拥塞通知|
|10|ECT(0)|这个包允许网络施加拥塞标记|
|01|ECT(1)|另一种具备ECN能力的编码，本例只使用10|
|11|CE|沿途已经有设备标记拥塞|

假设一个包的DSCP是26，低两位原来为10。整个字节的十进制数为26乘4再加2，得到106。标记后变为107。用107除以4取整数部分，结果仍然是26。这样，接收端能读出发生过拥塞，原先的服务类别也保留了下来。这里选26只是为了练习拆字段。

为什么图中LX要改这个包？看它旁边的Q3，蓝色部分已经超过橙色线。在一种常见实现里，交换机在出口队列上设置开始标记的下限和更积极标记的上限。两者之间按概率选择可标记的包，让部分发送者先减速。[英伟达的缓存与队列说明](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-42/Layer-1-and-Switch-Ports/Buffer-and-Queue-Management/)描述了按平均队列长度处理的例子。具体硬件可能按不同的占用统计或策略判定。无论哪一种，CE只表达已经遇到拥塞。它没有记录拥塞发生在哪台交换机、排了多少字节、源端该降到多少。

## 第二个动作，收到数据的网卡另外发一条消息

![接收端Host X向两个发送端返回拥塞通知包](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_5.jpg)

思科AI与机器学习数据中心网络白皮书图5 · 接收端Host X向两个发送端返回拥塞通知包　[看原图](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_5.jpg) · [出处](https://www.cisco.com/c/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.html)

这次先看右下角的Host X。绿色标签里的源IP变成X，目的IP变成A。另一条返回B。接收网卡看到了带CE的RoCEv2包，根据相关连接信息生成拥塞通知包，简称CNP。把原图里的A和B当作A100服务器的两个发送端点，X当作H200服务器的接收端点，就能顺着返回方向找到该减速的一侧。

先区分两件容易混淆的事。收到CNP，发端知道相关流在路上遇到了拥塞。要知道某次工作请求已经完成，仍需看传输和完成队列的语义。H200什么时候可以读这份梯度，还要按[显存可见性与缓冲区交接](03-网卡怎样直接读写GPU显存.md)处理。CNP里没有这样的交付承诺。

假设H端短时间收到同一条流的40个带标记包。逐个回报会使反向链路和网卡都多一批工作。[Zhu等人在2015年发表的DCQCN论文](https://www.microsoft.com/en-us/research/publication/congestion-control-for-large-scale-rdma-deployments/)中，接收端按流限制CNP发送频率。论文部署用的间隔是50微秒。若此前足够长时间没有发过，第一份标记可以触发立即反馈，随后一小段时间的标记可以合并。因此CE计数和CNP计数不必相等。现场要查网卡实现和配置，不能把50微秒套给所有机器。

## 第三个动作，源端决定减多少、何时加回来

DCQCN是为数据中心设计的量化拥塞通知算法。读原论文第3节时，把交换机记作拥塞点CP，H端网卡记作通知点NP，A端网卡记作反应点RP。前两步一直在传递信息，真正调整发送节奏的是RP。它要保存几项状态。

- **当前速率**决定这条流此刻允许按多快的节奏发。网卡可以拉开发包间隔，物理端口仍按原来的链路速率发送每一帧。
- **目标速率**记住降速以前的位置，供后面恢复时参考。
- **降速因子α**记录近期反馈的影响。连续收到反馈时它向1靠近，经历无反馈的更新周期时逐渐减小。

拿论文里的一个更新步骤做算术。假设某条流已经运行一阵，当前速率为200Gb/s，更新前α为0.4。收到一次有效反馈，先记住目标200，再按当前速率乘以“1减去α的一半”降到160Gb/s。若示例权重g取0.1，本轮更新后α等于0.9乘0.4再加0.1，得到0.46。下个无反馈更新周期按0.9乘0.46衰减到0.414。原论文初始化α为1，0.4只代表这里挑出的一个中间时刻。

假如没有新的降速事件，进入快速恢复时，每次把当前值和目标值取平均。160先到180，再到190，接着到195。恢复可以由计时器或累计发出的字节数推进。为何两个条件都需要？高速流很快就能发够一批字节。低速流若只能等凑够字节，恢复时间会拖得很长，计时器给了它另一次机会。之后还可逐步增加目标，试探空闲带宽。论文还描述了更快的增速阶段。具体网卡的首次降速、最小速率和增速规则要以该实现为准。

## 已经降速，为什么还会收到PFC

回到[20微秒的双流例题](07-交换机里的队列怎样变长.md)。先假设反馈尚未改变流量，两条流都按200Gb/s发往同一个200Gb/s出口。8微秒时积压200,000字节。这一刻若恰好标记一个包，从它排队、抵达H端、触发CNP，到A端减速后的数据抵达这里，假设又经过12微秒。积压还会增加300,000字节，到20微秒时正好500,000字节。这里的12微秒是算例给定的完整反馈延迟。

现在单独延长这次突发，假设两条流都降到160Gb/s，合计仍有320Gb/s。排队速度从每微秒25,000字节降到15,000字节，队列依旧变长。哪怕两个发送端都已响应，也可能触发[上一跳暂停](08-PFC怎样让上一跳暂停.md)。在原来20微秒就结束的短突发里，反馈甚至赶不上这一批数据。

这也解释了为什么不能直接拿两个阈值相减来求反应时间。ECN常看某个出口队列，PFC常看某个入口优先级组，二者可能共用缓存，又分别计算占用。调低一个出口的标记阈值，不能保证所有入口都不再触发PFC。

## 把证据按发收方向摆好

![同一交换端口的流量、暂停发送、暂停接收和ECN统计](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_16.png)

思科AI与机器学习数据中心网络白皮书图16 · 同一交换端口的流量、暂停发送、暂停接收和ECN统计　[看原图](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_16.png) · [出处](https://www.cisco.com/c/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.html)

把原图下半部放大。PFC Transmit与PFC Receive分成两行，下面才是ECN。先核对方向、单位和采样窗口，再读曲线。图里是交换端口，源网卡是否响应还要到主机侧找。按同一轮梯度交换查以下三处。

|已观察到|接下来补什么证据|
|---|---|
|交换出口标记增加|对应H端是否收到带CE的包，是否发出CNP|
|H端发出CNP|对应A端是否收到并处理，相关流的速率怎样变化|
|A端已经减速|其他流还送来多少，队列是否回落，哪一跳仍在暂停|

**自测。** 十六张卡里只有一张完成得晚，同时某个端口出现大量标记，能直接认定这个端口拖慢全局吗？先查晚到的那一块梯度是否在走这个端口，它在等待上游计算还是等待传输。下一课跟着[环上的同一块梯度](10-Ring怎样把十六份梯度合成一份.md)走完一圈，看看局部的一次等待怎样传到别的卡上。
