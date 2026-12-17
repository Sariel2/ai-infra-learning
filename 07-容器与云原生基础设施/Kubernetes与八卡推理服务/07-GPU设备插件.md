# 集群进阶07　Pod里写了一个8，谁挑出了八张具体的GPU？

把H机上的八张H200按机内位置暂记为甲、乙、丙、丁、戊、己、庚、辛。`engine`容器申请了八张。少一张都不行，选哪八张似乎不用费脑筋。那为什么还要部署一个设备插件，让kubelet专门做一次分配？

先把问题换成“第一个工作进程会用甲吗”。Pod清单没有提甲。调度器选定了H机，也没有替应用决定`cuda:0`指向哪张卡。**申请数量、分配的设备集合和进程内部的设备顺序，分别保存在不同的地方。** 这节沿着这三个地方追一次。

本例固定Kubernetes v1.34.0、NVIDIA设备插件v0.17.1和vLLM v0.10.2。两台机器的GPU都按整卡独占单元计数，不启用共享、切分或动态资源分配（DRA）。示例里的设备代称只用来做纸上匹配，实际软件栈、健康状态和任务分工仍需按节点核对。

## 应用还没提交，设备插件就开始工作了

设备插件是运行在GPU节点上的程序。它了解厂商如何辨认设备、判断健康状态和准备容器所需的设置。kubelet则知道本机有哪些Pod和容器。两者要先在同一个节点上找到对方。

读[NVIDIA插件的Start函数](https://github.com/NVIDIA/k8s-device-plugin/blob/v0.17.1/internal/plugin/server.go)，先找`Serve`，再找`Register`。插件先让自己的服务能够接收调用，随后到kubelet的注册入口报到。它们通过节点上的Unix域套接字交换gRPC消息。注册时带上接口版本、资源名`nvidia.com/gpu`和自己的服务入口。kubelet在[注册服务](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/cm/devicemanager/plugin/v1beta1/server.go)里检查版本和资源名，再按给出的入口连接回插件。

**图1　第一次请求由插件发起，后面换kubelet提问**

```mermaid
flowchart TD
A["插件开始提供本机服务"] -->|调用注册入口| B["kubelet检查资源名和版本"]
B -->|连接插件| C["核对可选能力"]
C -->|请求持续的清单| D["插件发送设备和健康状态"]
D -->|更新设备集合| E["kubelet计算节点资源"]
E -->|报告节点状态| F["调度器看到整卡数量"]
```

对照[设备插件接口定义](https://github.com/kubernetes/kubernetes/blob/v1.34.0/staging/src/k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1/api.proto)和[kubelet的连接实现](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/cm/devicemanager/plugin/v1beta1/client.go)。`ListAndWatch`建立一条返回流。插件先发当前设备清单，随后遇到健康变化再发更新后的清单。清单里有设备标识、健康状态，还可以有设备靠近哪些NUMA节点的信息。插件进程处于运行状态，不足以证明注册已经成功、第一份清单已经被收到。

本版NVIDIA插件在启用相应[健康检查](https://github.com/NVIDIA/k8s-device-plugin/blob/v0.17.1/internal/rm/health.go)时，会根据驱动管理接口报告的事件和过滤规则处理设备异常。不能把任何一条驱动告警都直接换算成“少了一张可分配的卡”。要对照插件实际报告和稍后更新的节点状态。

|观察时刻，假设信息已更新|节点容量Capacity|节点可分配总量Allocatable|已有申请|按数量还能再申请|
|---|---|---|---|---|
|首轮的A机|8|8|4|4|
|首轮的H机，绑定前|8|8|0|8|
|H机接下八卡Pod后|8|8|8|0|
|另一次练习，H机没有任务，一张仍在清单里但已不健康|8|7|0|7|

[kubelet计算容量](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/cm/devicemanager/manager.go)时，在本例正常注册的前提下，容量包括健康和不健康的已报告设备，可分配总量取健康设备数。[写入节点状态](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/nodestatus/setters.go)的总量不会因为一个Pod申请了八张就降到零。调度器还要扣掉它已经计入的申请。若工作中一张卡突然故障，已有容器也不会因此自动换到一张好卡上。处理这个问题还要看应用错误、任务恢复策略和备用容量。

## 八张卡在哪一步从数字变成了集合

回到[第05节的本机接纳](05-kubelet与CRI.md)。下面从Pod刚被绑定的时刻重放一遍。第06节先讲了模型卷，因为程序也需要那个目录。现在把时钟拨回本机接纳，看看为什么等卷期间就可能查到设备分配。

[容器管理器](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/cm/container_manager_linux.go)把设备管理器登记为拓扑管理器的资源提供者。即使采用`none`策略，[本机接纳逻辑](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/cm/topologymanager/scope.go)仍会调用各提供者的`Allocate`。这里有两个同名动作，分清谁在向谁请求，才能看懂源码里的两次分配。

**图2　kubelet先确定哪些设备，再请插件准备使用条件**

```mermaid
flowchart TD
A["容器需要八张整卡"] -->|节点接纳| B["设备管理器检查已有分配"]
B -->|首次分配| C["健康集合扣掉已占用项"]
C -->|不足八张| D["本次分配无法完成"]
C -->|数量足够| E["结合拓扑与可选建议选卡"]
E -->|提交具体设备列表| F["插件校验并生成答复"]
F -->|保存分配关系| G["本机缓存与检查点"]
```

|动作|收到什么|交出什么|
|---|---|---|
|kubelet内部的`Allocate`|Pod、容器和资源要求|为本次容器挑出八个设备标识，向插件请求准备|
|可选的`GetPreferredAllocation`|允许选择的设备、必须包含的设备、所需数量|插件建议的一组设备，最终选择由kubelet决定|
|插件的`Allocate`|已经挑出的具体标识|供运行时准备环境的配置|

在[设备管理器](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/cm/devicemanager/manager.go)里依次找`devicesToAllocate`与`allocateContainerResources`。第一次给这个普通容器选卡时，先从健康集合里减去已分配的设备。数量不足就无法凑齐。满足数量条件后还会考虑拓扑亲和性。插件可以提供建议，实际是否询问取决于它声明的能力和选择分支。现在八张全要，无论最后顺序如何，成功时集合里都得包含甲到辛。

为什么还需要保留这份关系？同一Pod的容器可能重启，节点还可能在稍后才完成[模型卷准备](06-CSI与模型卷.md)。如果每次准备启动都重新占八张，第二次就会跟自己冲突。设备管理器按Pod唯一身份、容器名与资源名记录结果，也会写本地检查点。kubelet重启后可以恢复已分配关系，但健康清单仍要等插件重新注册和报告。旧记录不能独立证明设备现在健康。

## 插件交出一份配置，谁把它变成实际访问能力

这个练习选[NVIDIA插件的环境变量策略](https://github.com/NVIDIA/k8s-device-plugin/blob/v0.17.1/README.md)，使用稳定设备标识，假设节点已正确配置兼容的NVIDIA容器运行时。插件在`Allocate`里检查已选设备，再由`getAllocateResponse`组织答复，把它们整理成列表，填入`NVIDIA_VISIBLE_DEVICES`。答复传回节点时，不需要把八张卡上的数据复制一遍。

**图3　选卡结果先保存，创建应用容器时再取用**

```mermaid
flowchart TD
A["已缓存的设备答复"] -->|取出本次容器设置| B["生成运行参数"]
C["卷和沙箱已经准备好"] -->|允许继续启动| B
B -->|环境变量等字段| D["CRI容器配置"]
D -->|选择已配置的运行时| E["准备设备访问和驱动库"]
E -->|进程启动| F["CUDA枚举设备"]
F -->|各工作进程选卡| G["分别提交设备操作"]
```

核对[运行参数生成](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/kubelet_pods.go)和[CRI配置组装](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/kuberuntime/kuberuntime_container.go)。在通常的创建路径上，kubelet从缓存中取得设备答复。如果节点重启过程中缓存缺失，`GetDeviceRunContainerOptions`在满足条件时可能重新发起分配。不要把每一次插件调用都理解为第一次启动。另一个可选动作`PreStartContainer`只在插件声明需要时调用，本例插件未提出这项要求。

CRI把环境设置等内容传给containerd。按本例的[运行时路径](https://github.com/NVIDIA/nvidia-container-toolkit/blob/v1.17.8/cmd/nvidia-container-runtime/README.md)，NVIDIA运行时与工具链根据选中的设备准备访问条件，应用随后才有机会加载计算所需的驱动库。若只有普通运行时收到一串环境变量，却没有任何执行设备准备的组件，进程依然可能打不开设备。

|设备从哪里进入配置|上游给出的信号|检查什么|
|---|---|---|
|[Docker进阶的命令](../Docker与八卡推理容器/06-NVIDIA容器工具链.md)|Docker守护进程处理`--gpus all`|设备申请与本例旧式钩子|
|本章的Kubernetes配置|kubelet取出插件为这个容器返回的设备列表|分配记录、交给CRI的配置和运行时选择|
|另一种CDI配置|插件可以通过接口给出合格的设备名称|运行时和设备描述是否支持并解析这些名称|

看到这几种路径后，切勿把`--gpus all`补到Pod的`args`里。本例那里写的是vLLM入口程序的参数。要核对的设备申请在`resources`里。设备插件也不负责安装每个进程使用的框架依赖，可以回到[GPU Operator的组件分工](../../06-智算硬件与系统架构/10-智算集群与数据中心/07-GPU-Operator怎样管理节点组件.md)查各自的职责。

## 八份分配记录能证明这次请求用到了八张卡吗

假设经授权的节点观测工具已从[kubelet的PodResources服务](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/apis/podresources/server_v1.go)取回一份脱敏记录。`List`可以按Pod和容器查分配关系。`GetAllocatableResources`描述节点可分配的资源集合，已经分给Pod的设备也可能在里面。[返回结构](https://github.com/kubernetes/kubernetes/blob/v1.34.0/staging/src/k8s.io/kubelet/pkg/apis/podresources/v1/api.proto)里要看资源名和设备列表，不能把返回的记录行数当成卡数。若按拓扑拆成多条，按同一容器、同一资源名合并后再按稳定标识去重。这版返回的Pod记录含名称和命名空间，不带Pod的唯一身份。发生重建时还要用采集时刻和同期对象记录排除同名旧实例。

**图4　把节点、进程和请求三种记录对到一起**

```mermaid
flowchart TD
A["同一Pod和容器的分配记录"] -->|按设备去重| B["节点侧的设备集合"]
C["八个进程的设备选择"] -->|转换成本机设备代称| D["成员对应的设备集合"]
B -->|核对是否一致| E["本次实际分工"]
D -->|核对有无重复| E
F["同一批次和计算轮次"] -->|核对活动时间| G["这条请求的参与证据"]
E -->|逐个成员比对| G
```

选用[vLLM单机多进程执行器](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/executor/multiproc_executor.py)。本轮各进程看到相同设备顺序，[工作进程初始化](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/worker/gpu_worker.py)用本机组内序号构造CUDA设备。下面另给一份已经核对过的逻辑序号到设备的映射。表的顺序来自练习观测，不由Pod里的数字8决定。

|工作进程的本机序号|0|1|2|3|4|5|6|7|
|---|---|---|---|---|---|---|---|---|
|各自选择的逻辑设备序号|0|1|2|3|4|5|6|7|
|现场核过的物理设备代称|丙|甲|乙|丁|戊|己|辛|庚|

所以本题的0号成员使用丙。容器可以通过运行时筛选设备，进程还可能用`CUDA_VISIBLE_DEVICES`进一步筛选或重排。跨机器直接比较`cuda:0`没有意义。若每个进程各自只看到一张卡，八条日志都写`cuda:0`也可以对应八张不同的物理卡。那是另一种启动方式，须逐进程核对。

**练习**　有人拿出八行工作记录，最后一列的庚变成了辛。与此同时，节点的分配记录里仍然有甲到辛。哪里值得先查？

**答案**　八行去重后只剩七个设备代称。先核对记录是否来自同一运行实例和同一轮，再检查各进程看到的顺序及实际选择。即使修正了映射，也可能只看到了预热。还要将一次合成请求的批次对到各成员的计算和通信记录。具体做法见[八卡执行](../Docker与八卡推理容器/07-vLLM八卡执行.md)。下一节转到[请求如何经网络抵达Pod](08-CNI与服务网络.md)，补上客户端到容器的另一半路径。
