# HBM叠了几层，为什么算不出一张卡有多快

先做一道看起来很简单的题。一张A100有80GB显存，一张H200有141GB。假设要读一遍已经在本卡显存里的16GB权重，后者能少等多少时间？

如果把141除以80，得到1.7625。这个数能帮助判断还放不放得下另一份数据。要算时间，缺少的量是每秒能从显存取出多少字节。下面先钻到一颗显存里看，再把单卡和整机的数字逐层分开。

## 一位数据从哪里来

在最简单的动态随机存取存储器单元中，一个小电容保存电荷，一个受控晶体管决定它何时与位线相连。记住[晶体管课](../01-半导体与芯片制造/01-从硅到晶体管和逻辑门.md)的栅极，选通一条字线，相当于让这一行的许多单元同时接触各自的位线。

电容很小。接上位线时，原来存的电荷只会让线上的电压发生很小变化。感应放大器把差异放大到能区分的两种状态，并恢复单元里的电荷。电荷也会随时间流失，所以存储器即使不接收新数据，也需要刷新。可以查[美光的存储基础课](https://www.micron.com/content/dam/micron/educatorhub/intro-to-memory/micron-intro-to-memory-presentation.pdf)里的DRAM单元和阵列。

一次打开一行后，对这一行里不同列的访问可以复用已经打开的内容。若同一个存储体接下来要访问另一行，就得先结束当前行的状态，再打开下一行。控制器把工作分给不同存储体，可以让一部分等待与其他传输重叠。后面说“带宽很高”，指的是有足够多的工作同时到达时，系统能持续交付很多数据。单次随机依赖读取仍然要等数据回来。

想象两个程序。第一个程序知道接下来一万个地址，可以让许多线程同时发出请求。第二个程序要把第一次读取的数当作第二次读取的地址，走完一万步之前都不能跳步。两者都读一万个数，第二个程序却没有同样多的独立请求把通道填满。要提高第二个程序的速度，得先找出能否同时追踪多条互不依赖的数据链。

## 一摞HBM里，哪些层真的存数据

![4GB HBM2的处理器、中介层、缓冲裸晶与存储裸晶](https://img.global.news.samsung.com/global/wp-content/uploads/2016/01/PHOTO-4GB-HBM2-DRAM-structure1-704x334.jpg)

三星原厂结构图 · 4GB HBM2的处理器、中介层、缓冲裸晶与存储裸晶　[看原图](https://img.global.news.samsung.com/global/wp-content/uploads/2016/01/PHOTO-4GB-HBM2-DRAM-structure1-704x334.jpg) · [出处](https://news.samsung.com/global/samsung-begins-mass-producing-worlds-fastest-dram-based-on-newest-high-bandwidth-memory-hbm-interface)

沿右边展开的存储层从下往上数。三星这款早期HBM2示例最下面有一片缓冲裸晶，负责将外部接口和上方存储层连接起来。上面的四片各标8Gb。小写b是位，四片一共32Gb，换成字节是4GB。把底部缓冲裸晶也当成一片同容量存储层，会多算1GB。

![4GB与8GB HBM2的层间连接](https://img.global.news.samsung.com/global/wp-content/uploads/2016/01/PHOTO-Cross-sectional-images-of-HBM2-DRAM2-481x334.jpg)

三星显微截面原图 · 4GB与8GB HBM2的层间连接　[看原图](https://img.global.news.samsung.com/global/wp-content/uploads/2016/01/PHOTO-Cross-sectional-images-of-HBM2-DRAM2-481x334.jpg) · [出处](https://news.samsung.com/global/samsung-begins-mass-producing-worlds-fastest-dram-based-on-newest-high-bandwidth-memory-hbm-interface)

上面两幅截面中的细线穿过硅片，层间还有较亮的接点。结合[上一节的封装横截面](01-从裸晶到CoWoS封装.md)，一次读取要解决两个方向的连接。沿堆栈高度把不同存储层连到基底，再沿封装里的横向布线连接到GPU。HBM把许多数据通道放在离计算芯片很近的地方。这样可以并行传很多位，代价是封装内需要大量密集连接，层间缺陷和散热也要一起处理。

## 为什么同为八层，容量和速度都能改变

![HBM3和HBM3E的容量标注与传输速率](https://d18r0a86za96sg.cloudfront.net/wp-content/uploads/2026/05/27144128/SK-hynix_Rulebreakers-Revolutions-3-HBM3E-Design_04.png)

SK海力士厂商对照原图 · HBM3和HBM3E的容量标注与传输速率　[看原图](https://d18r0a86za96sg.cloudfront.net/wp-content/uploads/2026/05/27144128/SK-hynix_Rulebreakers-Revolutions-3-HBM3E-Design_04.png) · [出处](https://news.skhynix.com/en/rulebreakers-revolutions-design-scheme-elevates-hbm3e/)

先用手遮住速度一行，只读容量。图上标出的是16Gb与24Gb，小写b代表位。分别除以8，得到2GB与3GB。这幅图没有标明层数。厂商在相邻正文谈传输速率时另行说明，比较的是两款八层产品。

做一个条件明确的计算。假设图中标注的是每片存储裸晶的容量，每摞各用八片同容量的存储裸晶，就会得到16GB和24GB。两个结果的数字恰好又是16和24，单位却变了。原因是除以8换单位和乘以8算层数恰好抵消。若把24Gb的裸晶叠十二片，结果是36GB，直接把小写b抄成大写B就不对了。

再打开速度一行。厂商这两款器件分别标出819GB/s和1.18TB/s。按十进制换算，速率增加约44%，容量增加50%。它们是每个器件的规格。没有整张GPU的配置说明，就不能拿其中任何一个数直接给服务器填表。

![存储裸晶与基底裸晶之间的数据和时序配合](https://d18r0a86za96sg.cloudfront.net/wp-content/uploads/2026/05/27144117/SK-hynix_Rulebreakers-Revolutions-3-HBM3E-Design_02.png)

SK海力士器件结构原图 · 存储裸晶与基底裸晶之间的数据和时序配合　[看原图](https://d18r0a86za96sg.cloudfront.net/wp-content/uploads/2026/05/27144117/SK-hynix_Rulebreakers-Revolutions-3-HBM3E-Design_02.png) · [出处](https://news.skhynix.com/en/rulebreakers-revolutions-design-scheme-elevates-hbm3e/)

看图右侧标出的Base Die，六相RDQS方案用在这一层。接收端既要收到数据，也要知道什么时候采样。速度越快，每一位留给接收端判断的时间越窄。原文讨论读数据选通信号RDQS的相位设计和基底电路如何配合。相位数、存储层数和堆栈数是三件不同的事。图中的六相不代表一张GPU装了六个这种器件。

### 引脚速率怎么换成字节带宽

在[美光HBM3E资料](https://www.micron.com/products/memory/hbm/hbm3e)中可以找到1024个数据I/O这一规格。为了手算，暂设每条数据线每秒传64亿位，即6.4Gb/s。这是练习给定值。全宽同时传输时，每秒是1024乘6.4，得到65536亿位。八位一字节，除以8得到819.2GB/s。速率已经是每秒传送的位数，不用再额外乘一次2。

再做一个只改一个条件的实验。假设堆栈从八层变成十二层，每片容量、外部数据线数量和每条线的速率都不变。容量变成原来的1.5倍，刚才那道带宽乘法却没有一项改变。若增加独立堆栈，同时增加控制器和布线，才有机会让整卡的接口总宽度也变大。能利用多少仍由产品实际开放的配置和工作负载决定。

这里引用两家存储厂商的数字说明计算方法。它们各自有不同的产品和测量条件。美光的资料确认过一款24GB八层HBM3E用于H200，仍不能据单个供货示例断言手上机器的全部物料。若按六个24GB做纸笔乘法得到144GB，再看产品表的141GB，也不能凭差额就断定有3GB坏掉或全部留给某一种功能。工程预算按具体型号和运行时可分配容量来做。

## 回到A100和H200，算一遍真实规格下的理想读数

采用[英伟达A100数据表](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf#page=1)和[H200产品表](https://www.nvidia.com/en-us/data-center/h200/)，只选表中列出的配置。1GB按十亿字节，1TB按一万亿字节。先假设权重确实从HBM读取一遍，连续传输，其他读写不争带宽，控制器可以跑满标称值。

|具体配置|标称显存|本地显存标称带宽|只读16GB的理想时间|
|---|---|---|---|
|A100 SXM 40GB|40GB HBM2|1555GB/s|10.29毫秒|
|A100 PCIe 80GB|80GB HBM2e|1935GB/s|8.27毫秒|
|A100 SXM 80GB|80GB HBM2e|2039GB/s|7.85毫秒|
|H200 SXM|141GB HBM3e|4800GB/s|3.33毫秒|
|H200 NVL|141GB HBM3e|4800GB/s|3.33毫秒|

以两款SXM的80GB和141GB为例。16除以2039再乘1000，约7.85毫秒。16除以4800再乘1000，约3.33毫秒。用未舍入结果相减约4.51毫秒，理想读取时间之比约2.35。回看开头的1.7625，它只描述容量比。

这里有两个很好的对照。A100两款80GB产品的容量相同，带宽不同。H200两款产品的容量和本地带宽都相同，能组成什么样的卡间互连却不能从这两列看出来。可以翻看[两种H200的实际接法](../../02-知识点/K03-从实物看八卡服务器.md)。

## 为什么端到端不一定快2.35倍

构造一段没有重叠的时间记录。一次迭代里，A100用8毫秒完成受带宽限制的部分，另外12毫秒花在其他计算、调度和通信上。假设只把前8毫秒按2.35倍缩短，其他条件不动。新时间约为8除以2.35再加12，得到15.4毫秒。端到端从20降到15.4，速度约为原来的1.30倍。即使读显存完全不要时间，12毫秒也不会消失。

再换成服务问题。处理提示词时同一层的一批输入可以共用读入的权重，矩阵计算可能变得重要。逐个生成词元时，小批次往往难以摊薄权重读取成本。上下文继续变长，读取历史键值又会增加显存流量。要判断哪一步受限，至少要把首个词元、后续生成、批量和上下文长度分开记录。

**验收题**　一次复制把16GB数据从本卡的一片显存放到同卡另一片，耗时10毫秒。能把结果直接与上表比较吗？

按用户有效载荷计算是1600GB/s。按[CUDA有效带宽定义](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#effective-bandwidth-calculation)，完整读16GB又写16GB，合计32GB除以0.01秒，得到3200GB/s。两种分子回答不同的问题。缓存和额外访存会让真实HBM流量与逻辑字节数不同。如果对一张标称2039GB/s的卡算出了后面这个值，先查计时、异步同步点、源和目标的大小、缓存命中和实际设备，不能拿一次算式宣布突破硬件上限。

下一课再看另一道问题。一份96GB的权重放进[八张卡所在的机器](03-从一颗封装到八卡服务器.md)，究竟是哪一张卡要为它分配空间？
