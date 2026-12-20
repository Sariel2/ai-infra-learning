# PFC怎样让上一跳暂停

[上一课](07-交换机里的队列怎样变长.md)有两条200Gb/s的流一起挤向一个200Gb/s出口。20微秒后，已经积压了500,000字节。如果缓存只剩最后一小片空间，交换机能不能告诉发包的人，先等等？

先站到H200服务器旁的叶交换机上。它看到的是一根根连着邻居的线。最近的发包者可能是一台脊交换机，真正生产梯度的A100还隔着好几跳。**优先级流量控制（PFC）先解决眼前这根线的问题。** 接收端发送一帧控制消息，请直连邻居暂时停发某些优先级的数据。等缓存有了余量，再让它继续。

## 先把“谁暂停谁”读对

![叶交换机LX向脊交换机S1发出暂停请求](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_7.jpg)

思科AI与机器学习数据中心网络白皮书图7 · 叶交换机LX向脊交换机S1发出暂停请求　[看原图](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_7.jpg) · [出处](https://www.cisco.com/c/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.html)

先认底部的三个端点。Host A和Host B在左边发送，Host X在右边接收。中上方的S1把流量送到右侧LX，再由LX发给X。注意标着PFC的小箭头，它从LX指向S1。数据沿着这根线往右下方走，暂停请求往左上方走。

假设S1收到了对优先级3的有效暂停请求，而且它在这个方向上支持并响应PFC。接下来S1暂时不向LX发送这个优先级的新数据帧。LX仍可往Host X发送已积压的数据，这正是让缓存空出来的机会。反向从LX到S1的普通数据也不会因为这一个请求自动停止。其他优先级仍有机会使用该链路，能拿到多少带宽还取决于调度。

原图把端点画成三台主机，适合辨认控制帧的方向。把它换成两台八卡服务器时，可以让两个发送端点对应A机上的两个端口，让X对应H机上的一个端口。留意原图里S1到LX只有一条线。如果它和LX到X一样快，且没有其他流量汇入，这一条线本身不能持续送来两倍的数据。要复现上节的算例，需有两个入口在LX汇合，或让上游链路更快。只看两条流的名字会把拥塞位置猜错。

## 一个优先级里可能装着许多份梯度

以太网整条链路暂停时，旁边一个只发几百字节的小请求也得等。PFC把可暂停的范围细分为8个优先级，编号0到7。假设一批训练数据归到3，管理流量归到0。请求暂停3时，0可以继续发。如果另一份独立训练的梯度也在同一条链路上使用3，它就会一起受影响。

优先级从哪里来？带VLAN标签的帧有3位PCP字段，能表示8种取值。IP报文头还有6位DSCP字段，能表示64种取值。设备可以按自己的分类规则信任某个字段，再映射到内部流量类别、接收侧的优先级组和发送队列。[Juniper的流控说明](https://www.juniper.net/documentation/us/en/software/junos/traffic-mgmt-qfx/topics/concept/cos-qfx-series-congestion-notification-understanding.html)给出了按链路分优先级的实例。

一条DSCP值为某个数字的流，到下一跳究竟落在哪个队列，要逐端口核对映射。图里写Q3，无法据此指定现场用哪个DSCP值。控制帧里也没有GPU编号和训练任务号。交换机不能按第几张卡、哪个梯度桶来暂停。

## 暂停请求里到底写了多久

读[AMD以太网MAC文档中的PFC帧格式](https://docs.amd.com/r/en-US/pg051-tri-mode-eth-mac/Priority-Based-Flow-Control-Frames)，先找两组字段。第一组是16位的使能向量，其中8位分别决定是否更新对应优先级的暂停计时器。第二组是8个16位的时间值，每个优先级一个。

假设只选中优先级3。把它的时间值写成1,000，代表1,000份时间，每份等于以该链路速率传输512比特所用的时间。用200Gb/s计算，一份为2.56纳秒，1,000份就是2.56微秒。换成100Gb/s，同一个数字要等5.12微秒。它表达的是时间，不能解释成允许再发1,000个包。

暂停期间又收到有效请求，计时可以更新。仍缺空间时，接收端能继续请求暂停。若提前腾出空间，可以选中3并把对应时间设为0，允许它恢复发送。若没有刷新，计时结束也可恢复。注意“这次没选中3”和“选中3并给0”会产生不同结果。前者不更新3原有的计时器。

## 练习，三次非零请求让链路停了多久

仍看S1发往LX的200Gb/s端口，A机送往H机的两份梯度都经过它。只研究优先级3。以下合成时刻取自S1本地计时器更新的瞬间，假设该优先级一直有数据待发，没有正在发送的帧需要收尾，也没有别的停发原因。

| 时刻，微秒 | 是否选中优先级3 | 对应时间字段 |
|---|---|---|
| 0 | 是 | 1000 |
| 1.280 | 是 | 750 |
| 2.560 | 是 | 500 |
| 3.072 | 是 | 0 |

每收到一行，先把原来写在纸上的恢复时刻划掉，再用这一行的时刻加上新的暂停时长。检查下一行是否赶在计时器到期前生效。算完再试一次，把最后一行的“是”改成“否”。

**核对时间线。** 第一次应在2.560微秒到期。第一次刷新发生在1.280微秒，加上`750 × 2.56 = 1920`纳秒，改到3.200微秒。第二次刷新在2.560微秒，加上1.280微秒，改到3.840微秒。两次刷新都赶在当时的到期点之前，中途没有恢复。

最后一行选中3且给0，计时器提前清零。整段停发3.072微秒。若把三次非零字段直接相加，算出的时长是`2250 × 2.56 = 5760`纳秒，即5.760微秒，多算了2.688微秒。如果最后一行没有选中3，就会一直停到3.840微秒，即使那个字段里碰巧填了0。

H机所连的LX向S1发出的这四帧，只能说明这一跳的控制过程。假设A机端口同时没有收到暂停，也不能排除中间这一段曾经停发。排查八卡训练时，把相同优先级、相同方向的暂停时段与梯度等待时段对齐。实际还要考虑队列里是否有数据、链路有没有在送其他优先级的帧，不能把3.072微秒直接加到训练步耗时上。

## 为什么要在缓存填满之前发

![暂停阈值、恢复阈值与预留缓冲空间](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_6.jpg)

思科AI与机器学习数据中心网络白皮书图6 · 暂停阈值、恢复阈值与预留缓冲空间　[看原图](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_6.jpg) · [出处](https://www.cisco.com/c/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.html)

从底往上读，先看到绿色的xON，再看到红色的xOFF，最后是Headroom。占用上升到暂停阈值时，就得向上游发出请求。请求还要等发送机会、沿线传播、被上游识别。上游可能正在发一帧，链路中还有已经发出的数据。在最后一段抵达之前，接收端仍要给它留位置，这部分余量叫Headroom。

只算一个持续按200Gb/s到达的入口。假设从触发暂停到最后的在途数据抵达一共4微秒，期间没有数据排走，就还要接纳约100,000字节。这个假设已经把最后一帧的抵达算在4微秒里。换成实机，还要核对线长、端口速率、帧长、设备反应时间、缓存单元和多入口的预留方式。直接照抄100,000字节可能留少了，也可能挤掉本可给其他队列用的空间。

为什么恢复线低一些？假设刚腾出一帧就恢复，一帧进来又得暂停。等占用回落到更低的xON再恢复，留出一段可连续接收的空间。图中两条线用来说明这个过程。以[英伟达Cumulus的实现说明](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-42/Layer-1-and-Switch-Ports/Buffer-and-Queue-Management/)为例，发出PFC依据入口缓存占用。上节算出的500,000字节是争用同一出口的总积压，分到各入口的量还未知，不能直接拿来和某个入口的xOFF比。

## 为什么远处没有拥塞的流也会停

![S1接着向L1和L2分别发出暂停请求](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_8.jpg)

思科AI与机器学习数据中心网络白皮书图8 · S1接着向L1和L2分别发出暂停请求　[看原图](https://www.cisco.com/c/dam/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.docx/_jcr_content/renditions/cisco-data-center-networking-blueprint-for-ai-ml-applications_8.jpg) · [出处](https://www.cisco.com/c/en/us/td/docs/dcn/whitepapers/cisco-data-center-networking-blueprint-for-ai-ml-applications.html)

比较前两台交换机的水位。S1暂时不能把这个优先级的数据发给LX，可是左下方L1、L2还在给S1送。等到S1自己的入口也开始吃紧，它可能分别给L1、L2发送新的暂停请求。每一跳都是本地条件触发的一次新决定。LX最初发出的控制帧到S1就结束了。

再给L1加一条发往别处的流。如果它也要经L1到S1这根线，且使用同一个被暂停的优先级，即使它的最终出口空着，它也过不去。如果被阻塞的包排在共享先进先出队列前面，后面本可前进的包也会等，这就是队头阻塞。把包分到独立队列有助于减少共同排队，但同一链路同一优先级被整体暂停时，该优先级里的流仍会一起停。

八卡联合训练里，一个慢分块可能使其他卡迟迟拿不到完整结果。排查时先核对本轮传输方向。假设A机网卡向交换机发梯度，网卡上对应优先级的**接收暂停**增加，说明邻居请求它停发。网卡的**发送暂停**增加，则要看A机接收方向。再对照邻居另一端的计数和暂停时长。[英伟达网卡优先级计数器](https://docs.nvidia.com/networking/display/nvidia-mlnx-ofed-documentation-v24-07-0-6-1-0.0.pdf#page=187)列出了这些统计。多次刷新可能只是一次持续的停顿，控制帧数量不能直接换算成训练损失。

**自测。** 收到暂停后缓冲区没有溢出，训练为什么还越来越慢？持续送进来的数据仍多于能发出的数据，等待只是移到了上游。下一课看[怎样把拥塞消息送回源网卡](09-从ECN标记到DCQCN降速.md)，让它减少后续发送量。这里的PFC属于以太网，原生InfiniBand的数据虚拟通道另有链路信用机制。
