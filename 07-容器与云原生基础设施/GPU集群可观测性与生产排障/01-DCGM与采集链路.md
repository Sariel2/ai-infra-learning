# 监控排障01　八张A100只剩七条曲线，先查哪一层？

A机八张A100，H机八张H200。刚才两台机器的看板上还能看见十六张卡，现在A机这一行只剩七条显存曲线。同事问，能不能把第八张卡从可调度资源里扣掉？

先打开两份原始记录。A机驱动还列得出八张卡，监控采集目标最近一次抓取也成功了。这两条信息并不矛盾。**要找的是第八个设备标识在哪一层消失，暂时不要把没有曲线的卡记成空闲，也不要直接判断硬件损坏。**

## 一张卡上有好几个数字，谁在什么时候读

从后端服务的视角看，访问一次`/metrics`很像查一份缓存。最里面的DCGM负责跟踪设备和采样，DCGM Exporter把所需字段组织成文本，Prometheus按周期发出HTTP请求，再把返回值存成时间序列。Grafana打开图表时通常向Prometheus查询，不会为了画每一个点去敲一次GPU。

**图1　同一次显存读取要经过的程序**

```mermaid
flowchart TD
A["驱动报告八张卡"] -->|登记实体| B["DCGM主机引擎"]
C["Exporter选择字段和周期"] -->|登记监视| B
B -->|按字段保留带时间的值| D["引擎中的样本缓存"]
E["Prometheus定时发出请求"] -->|读取指标端点| F["Exporter汇集最近读数"]
D -->|按设备取值| F
F -->|返回带标签的样本| G["Prometheus时间序列"]
G -->|按查询条件取数| H["Grafana画图"]
```

DCGM的主机引擎叫Host Engine。它知道本次运行中有哪些实体，例如物理卡、MIG实例和交换设备。把“哪几张卡”和“关心哪几个字段”分别组成集合，请引擎定期监视，就不用每个看板各自安排一遍底层读取。缓存还保留采样时间和有限历史，进程重启后不能指望旧记录都在。

回看[硬件课里的两种部署原图](../../06-智算硬件与系统架构/10-智算集群与数据中心/06-DCGM怎样发现一张卡不适合接任务.md)。内嵌模式下，引擎跟着Exporter运行。连接独立的`nv-hostengine`时，重启Exporter未必清空后者的历史。如果命令行连到另一份引擎，两个进程对同一张卡持有不同的样本也不奇怪。查[DCGM管理指南](https://docs.nvidia.com/datacenter/dcgm/latest/learn/getting-started-for-system-administrators/index.html)时先找实体、监视和保留样本，再核对[独立引擎的客户端兼容条件](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)。

|观察位置|能回答什么|还不能回答什么|
|---|---|---|
|驱动枚举|这一刻驱动能否识别这张卡|上次采样是否成功|
|主机引擎|这份引擎是否有该实体和字段的有效样本|监控系统是否收到|
|Exporter原始输出|本次返回有没有这张卡、这个字段、这些标签|服务器怎样改写或删除了标签|
|Prometheus原始序列|数据库能查到哪些样本|看板是不是把其中一部分过滤了|
|Grafana面板|这个查询经过变量和转换后的结果|缺口发生在哪一层|

## 两个十五秒相遇，读到的数有多新

本卷固定读NVIDIA的dcgm-exporter标签`4.4.1-4.6.0`。从[启动参数](https://github.com/NVIDIA/dcgm-exporter/blob/4.4.1-4.6.0/pkg/cmd/app.go#L120-L146)看，这版程序的采集间隔默认值是30000毫秒。练习明确假设已经设置`--collect-interval=15000`，同时让Prometheus每15秒抓一次。只改后者，不能保证前者也改成15秒。

沿[监视列表](https://github.com/NVIDIA/dcgm-exporter/blob/4.4.1-4.6.0/internal/pkg/devicewatchlistmanager/device_watchlist_manager.go#L78-L90)看，程序把毫秒乘1000，交给使用微秒的监视接口。再看[HTTP处理入口](https://github.com/NVIDIA/dcgm-exporter/blob/4.4.1-4.6.0/internal/pkg/server/server.go#L179-L190)和[设备采集器](https://github.com/NVIDIA/dcgm-exporter/blob/4.4.1-4.6.0/internal/pkg/collector/gpu_collector.go#L86-L109)。抓取到来才汇集各项读数，其中设备字段走的是最近值查询。

**图2　同一张卡的两个时钟**

```mermaid
flowchart TD
A["第零秒已用一万MiB"] -->|先入缓存| B["第十四秒抓到旧值"]
C["第一秒起稳定增加两千MiB"] -->|下一次取样| D["第十五秒缓存更新"]
D -->|等待下一次抓取| E["第二十九秒读到一万二"]
B -->|对照前后差值| F["监控侧首次发现变化"]
E -->|新样本到达| F
```

|从观测起点起算|这次发生了什么|监控端可见值|
|---|---|---|
|第0秒|引擎在这一刻取得10,000MiB|尚未抓取|
|第1秒|应用持续多占2,000MiB|缓存还在原值|
|第14秒|第一次抓取|10,000MiB|
|第15秒|引擎取到12,000MiB|数据库仍是上次抓取结果|
|第29秒|第二次抓取|12,000MiB|

这是按题设推演的一条时间线。变化持续了28秒，Prometheus才首次看见。若引擎只在这些时刻读取当前占用，而新增占用在第10秒前就释放了，两次读取还可能完全错过它。带内部统计窗口的利用率和会累计的能量计数器，不能照搬这个瞬时占用例子。

[该版GPU输出模板](https://github.com/NVIDIA/dcgm-exporter/blob/4.4.1-4.6.0/internal/pkg/rendermetrics/render_metrics.go#L43-L53)没有为这类样本附上原始硬件采样时间。Prometheus的[时间戳函数](https://prometheus.io/docs/prometheus/latest/querying/functions/#timestamp)能告诉你库里这条样本有多旧。要知道引擎里的值从何时起没再更新，还需对照引擎的样本时间。规则评估、持续条件和通知发送又各有时间，后面的告警实验会接着算。

## 作业刚换了，曲线应该算到谁头上

以下用A0到A7、H0到H7给十六张卡起教学代称。本卷每台机器一个Exporter，只用独占整卡。Prometheus抓取作业名为`dcgm`，另外附加`cluster`和`node`，两机的节点标签分别为`a`和`h`。真实配置要检查重标记后的最终标签，Exporter不会自动替你定义这套命名。

不开旧命名选项时，本例设备标签为大写`UUID`。`gpu="0"`这样的本机序号在另一台也有，重启后还可能重新排列。用集群、节点、设备唯一标识找硬件，再把时间和Pod身份补上，才能把这一段工作归到具体应用。

**图3　设备和容器要按同一个分配时段关联**

```mermaid
flowchart TD
A["设备样本含唯一标识"] -->|核对标识类型| C["Exporter建立设备映射"]
B["kubelet报告Pod占用设备"] -->|读取本机接口| C
C -->|附加容器与命名空间| D["带工作负载信息的指标"]
E["作业起止和容器重启记录"] -->|核对同一时段| F["判断这一段属于哪次运行"]
D -->|检查采样是否跨越交接| F
```

开启Kubernetes映射后，Exporter可通过kubelet的[PodResources接口](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)获取设备分配关系。读[映射源码](https://github.com/NVIDIA/dcgm-exporter/blob/4.4.1-4.6.0/internal/pkg/transformation/kubernetes.go#L167-L189)会发现，本机接口文件不存在时，这条分支可以跳过映射。此时设备曲线可能还在，按Pod查却没有结果。

|同一张A3的记录|这时可以得出什么结论|
|---|---|
|第15秒，设备采样时旧微调进程还在|读数可能含旧任务的显存|
|第19秒，旧Pod释放设备|旧任务的分配已经结束|
|第23秒，新Pod获分配|映射已可能指向新任务|
|第29秒，Exporter取到第15秒的值并关联当前Pod|即使标签已是新Pod，也不能把这条旧值全部归给新任务|

还要分清采集器自己的Pod和占用GPU的Pod。服务发现与Exporter都提供`pod`标签时，检查抓取设置和最终样本，防止把采集器名字当成训练作业名。时间切片或MIG会改变映射粒度，不能直接套用本例的一卡一份作业。

## 把第八条曲线找回来

先移除看板上的工作负载筛选，回到[本版默认字段](https://github.com/NVIDIA/dcgm-exporter/blob/4.4.1-4.6.0/etc/default-counters.csv)的`DCGM_FI_DEV_FB_USED`，单位是MiB。以下查询省略了告警规则对异常数值的额外检查，练习中先假定所有显存值都合法。

```promql
count by (cluster, node) (
  group by (cluster, node, UUID) (
    DCGM_FI_DEV_FB_USED{job="dcgm",UUID!=""}
  )
)
```

内层将相同设备的多条序列折成一个存在标记，外层再数设备。若A0至A6各有一条，A3又多报一条，直接数行恰好为8，按标识去重只有7。若整台机器没有这个字段，表达式可能连这一行都没有。要从独立的预期节点清单找出缺席者，不能把“没行”当成“恰有八张”。

|现场证据|下一步|
|---|---|
|目标仍受监控且`up`为0，或者预期的目标消失|沿采集目标检查服务发现、连接与抓取错误。先查CourseExporterMissing对应的条件|
|抓取成功，但合法的显存序列只覆盖七张|按CourseGPUInventoryShort追查覆盖率。持续两分钟仍是采集视图不完整，尚未证实掉卡|
|同一时刻Exporter输出八张，Prometheus只见七张|检查采样时刻、指标重标记、查询范围和过滤条件|
|无筛选时有八张，只按训练Pod查见七张|回看分配记录和映射。第八张可能没有对应的训练容器|

本版[数值转换](https://github.com/NVIDIA/dcgm-exporter/blob/4.4.1-4.6.0/internal/pkg/collector/gpu_collector.go#L373-L408)会跳过多类空白、不支持和无权限标记。字段缺失不能统一补零。换版本还要复查名字和量纲，例如[4.10.0的字段配置](https://github.com/NVIDIA/dcgm-exporter/blob/4.10.0/etc/default-counters.csv)中已出现`DCGM_FI_DEV_FB_USED_BYTES`。拿字节去套MiB的显示单位，读数会放大1,048,576倍。

**揭开开头的例子。** 同一采样窗口，Exporter和Prometheus都能按设备标识找到八张。旧看板只保留指定命名空间的Pod，A7刚完成任务，分配表中已经没有它。去掉筛选，第八条曲线回来。用相同时间范围切回原筛选，它再次消失。这次可以确认是面板显示范围变化。若连驱动层也无法访问A7，再继续第07节的设备故障排查。
