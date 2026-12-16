# Device Plugin怎样把GPU交给容器

H机的设备插件已经运行。调度器把Pod绑定到了这台八卡H200服务器上，训练容器里却还查不到任何GPU。先问一句，调度器做出决定时，到底选中了H机，还是选中了H机里的八个设备编号？

本课沿用[K16的传统扩展资源方式](../../02-知识点/K16.md)。每台机器一个训练Pod，里面只有一个容器申请GPU，本题要求独占整卡，关闭共享和MIG。只看`nvidia.com/gpu`这一项。使用动态资源分配DRA的集群还会涉及设备声明和分配结果，不能照搬本课的调用顺序。

## 谁先发起第一次请求

![kubelet与设备插件分别提供的两个gRPC服务](https://raw.githubusercontent.com/kubernetes/enhancements/master/keps/sig-node/3573-device-plugin/device-plugin-overview.png)

Kubernetes设备插件设计提案原图 · kubelet与设备插件分别提供的两个gRPC服务　[看原图](https://raw.githubusercontent.com/kubernetes/enhancements/master/keps/sig-node/3573-device-plugin/device-plugin-overview.png) · [出处](https://www.kubernetes.dev/resources/keps/3573/)

从图中右上角的Device Plugin看起。插件有一个客户端角色，也有一个服务端角色。第一条横线从右往左，插件要找本机的kubelet登记。下面两条线又连接到右侧的Device Plugin gRPC Server，随后kubelet需要向插件查询和申请设备。两个进程都在同一台主机上，它们通常通过本地Unix套接字通信。

把它想成同一台机器上的两个服务。只知道登记处的位置，kubelet怎么找到后来加入的插件？插件先把自己的服务启动起来，再去登记处`/var/lib/kubelet/device-plugins/kubelet.sock`调用`Register`。登记的几个字段可以在[Kubernetes v1.33.0的接口定义](https://github.com/kubernetes/kubernetes/blob/v1.33.0/staging/src/k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1/api.proto)里找到。

|字段|它回答的问题|
|---|---|
|Version|双方能否用同一版设备插件接口交谈|
|Endpoint|kubelet应该到设备插件目录下哪个套接字找我|
|ResourceName|我负责哪种资源，Pod里用什么名字申请|
|Options|我是否实现优选建议，容器启动前是否需要额外准备|

仔细看这张表，里面没有“这台机器还剩八张卡”。登记只让双方有了联系。数量来自下一次通信。

## 为什么要一直保持一条连接

kubelet向插件发起`ListAndWatch`调用。插件先送一份设备表，每项有设备ID和健康状态，还可以携带拓扑信息。此后清单变化，插件通过这条流再送更新后的列表。kubelet在节点上保留具体编号，把按资源名汇总的数量写进节点状态。调度器通常按这些数量选择节点。

对照[英伟达设备插件v0.17.1的server.go](https://github.com/NVIDIA/k8s-device-plugin/blob/v0.17.1/internal/plugin/server.go)。找到`ListAndWatch`里第一次发送设备列表的位置，再找读取健康事件的分支。收到相应事件后，这版实现先把设备标为不健康，再把更新后的列表发出去。监控图里利用率跌到零，并不会自动触发同样的操作。

先让H机上的八个设备都健康。已有两个独占请求各占一张，另外一张尚未分配的卡随后报告不健康。等状态更新后，做一次手算。

|时间点|Capacity|Allocatable|已请求|新请求按数量最多还能拿到|
|---|---|---|---|---|
|刚登记并上报完整健康清单|8|8|0|8|
|两个单卡请求已占用|8|8|2|6|
|一张空闲卡被标为不健康|8|7|2|5|

这里Capacity记录设备插件上报的总量，Allocatable描述可供调度考虑的资源总量。任务申请后，已有请求记在另一边。表中最后一列才做减法，还没有考虑CPU、内存、亲和性和其他限制。八卡训练Pod在第二行就已经放不下了。

现在把坏卡换成一张已经交给训练的卡。根据[Kubernetes设备插件说明](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)，原Pod仍关联这台设备。kubelet不会因为收到健康变化就把运行中的CUDA上下文搬到另一张卡上。此时要沿设备ID找受影响的容器和作业，不能只看最后一列算出正数就告诉用户训练一切正常。

## 绑定之后，哪张卡归哪个容器

![设备插件的注册、发现、分配和停止四个阶段](https://raw.githubusercontent.com/kubernetes/enhancements/master/keps/sig-node/3573-device-plugin/device-plugin.png)

Kubernetes设备插件设计提案原图 · 设备插件的注册、发现、分配和停止四个阶段　[看原图](https://raw.githubusercontent.com/kubernetes/enhancements/master/keps/sig-node/3573-device-plugin/device-plugin.png) · [出处](https://www.kubernetes.dev/resources/keps/3573/)

先读左下方Allocation Phase。箭头从kubelet指向插件，下面还有一次返回。这里要特别留意原图的年代。上半部分把发现简写成ListWatch，左上角把启动服务画在登记之后。读现行实现时按官方接口的`ListAndWatch`和先启动服务、再登记的要求。右下的卸载驱动也属于早期设计中的可选动作，结束一个训练容器不应把其他作业依赖的节点驱动一并卸载。

暂时换成一份两卡练习，给选择留出余地。假设八张健康卡的纸面编号为0到7，0和1已经分配，其他可用。调度器完成节点绑定后，H机的kubelet要为这个容器找到两个具体ID。

1. **先筛选可用集合。** 从设备表中排除不健康和已分配的设备。若启用了拓扑管理，还要结合实际可用的拓扑提示。编号相邻本身不能证明共用一条近路。
2. **有条件地询问插件。** `GetPreferredAllocation`是可选调用。kubelet可以交出可用ID、必须包含的ID和需要的数量。插件可能建议2和3。建议是否采用由kubelet的设备管理逻辑决定。并非每次分配都要经过这一步。
3. **拿确定的ID请求准备。** `Allocate`的输入已经是一组具体设备ID。插件检查这些ID，返回容器访问它们所需的信息。这里没有上传训练数据，也不会创建模型权重。
4. **把结果交给容器运行时。** kubelet保存分配结果，创建容器时把相应配置带到容器运行时接口CRI。若插件声明需要`PreStartContainer`，启动前还应完成这个步骤。它也是可选的。

读[Kubernetes v1.33.0的设备管理器](https://github.com/kubernetes/kubernetes/blob/v1.33.0/pkg/kubelet/cm/devicemanager/manager.go)，先找`devicesToAllocate`和`callGetPreferredAllocationIfAvailable`，再沿着返回的ID找调用插件分配的位置。回到八卡作业，若恰好只有八张整卡且都要用，已经没有挑两个近邻的余地。此时仍可优化进程怎样映射到卡、哪张卡靠近哪块网卡。

## 有了ID，为什么容器里还可能看不到卡

对照[插件v0.17.1的设备列表传递策略](https://github.com/NVIDIA/k8s-device-plugin/blob/v0.17.1/README.md)。同一组ID可以有不同的交付方式。

- **环境变量方式。** 插件可用`NVIDIA_VISIBLE_DEVICES`传递要暴露的设备。还要有相应的运行时支持，才能把设备和必要的驱动库带进容器。只在普通容器里写一个同名字符串，无法独立完成这件事。
- **CDI方式。** 容器设备接口CDI用设备名称关联一份设备描述，描述中列出需要的设备节点、挂载等。`cdi-annotations`通过注解指定设备，`cdi-cri`通过CRI的专用字段传递。沿用后一条路时，检查kubelet、CRI实现及容器引擎能否传递、解析相应名称，还要核对设备描述有没有随硬件状态更新。

容器拿到主机上的两张卡后，应用可能只看见逻辑0号和1号。`CUDA_VISIBLE_DEVICES`还能进一步筛选或重排进程可见设备。要确认实际用了哪一张，拿分配的稳定设备ID与容器内查询结果对应，不要直接比较两边的序号。

## 重启之后，为什么昨天的记录不够用

kubelet重启时会清理设备插件目录里的旧套接字。插件需要发现变化并重新注册。kubelet也会利用本机保存的分配记录恢复已有关系。重新发现设备的过程与释放旧Pod占用是两件事。

**自测。** 训练Pod已经绑定H机，容器却起不来。若最新事件还在报告插件分配失败，先从本机登记、健康清单和分配的ID查起。若分配已成功，运行时却找不到CDI设备，就沿上一段核对设备描述和运行时。若容器已经识别八张GPU，只有七个训练进程报到，接下来应查启动器和进程退出情况。三个现象只有最后一个需要先去数训练进程。
