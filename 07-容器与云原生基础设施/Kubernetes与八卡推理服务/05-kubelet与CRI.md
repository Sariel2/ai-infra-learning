# 集群进阶05　八张卡已经算到Pod头上，为什么还没有vLLM进程？

H机的八张H200刚才都能用，现在另一个申请整卡的Pod已经排不进去了。你问管理服务的同事，模型加载到哪一片了？他翻了半天，只找到一条挂载失败的事件，连应用日志都没有。两边的记录可能同时成立吗？

可以。在[调度那一节](04-调度与八卡分配.md)里，A机上的八张A100已经有四张被申请，只有H机能完整容纳这份新工作。调度器把Pod绑定到H机，这份申请就会占用该机的调度预算。至于容器什么时候能执行第一行程序，需要再跟着H机上的节点代理kubelet走一遍。

本节沿Kubernetes v1.34.0和containerd v1.7.25的Linux代码读。仍用一个普通Pod、一个应用容器`engine`，没有初始化容器和额外代理，不使用主机网络或独立用户命名空间。代码版本用于定位实现，两台服务器上的实际版本和配置需要现场核对。

## 谁通知H机该干活了

打开kubelet的[API数据源](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/config/apiserver.go)，看`NewSourceApiserver`传进去的筛选条件。集群里有许多命名空间，H机要持续跟踪的是其中`spec.nodeName`指向本机的Pod。调度器通过API完成绑定后，这个Pod就符合H机的筛选条件了。无需再由调度器远程登录H机执行一条启动命令。

kubelet用反射器（Reflector）维护它关心的对象集合。先取得当前状态，再接收后续变化。即使启动kubelet时绑定早已完成，仍然能从当前集合找到自己的任务。这里最有用的是对象的唯一身份UID。删除后重建的Pod可以复用名字，却会获得新的UID。

**图1　从绑定记录到一轮本机工作**

```mermaid
flowchart TD
A["API保存节点绑定"] -->|本机筛选匹配| B["H机收到Pod更新"]
B -->|加入本机管理| C["检查能否接纳"]
C -->|拒绝| D["报告原因和失败状态"]
C -->|通过| E["按Pod身份安排工作"]
E -->|合并待处理变化| F["执行一次同步"]
F -->|观察实际状态| G["向API报告进度"]
```

[处理新Pod的入口](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/kubelet.go#L2666-L2702)叫`HandlePodAdditions`。它先把新到的任务交给[本机分配管理器](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/allocation/allocation_manager.go#L694-L707)。看`canAdmitPod`，它排除当前Pod自己，拿着本机其他已接纳的Pod，依次请各个处理器检查。一个处理器拒绝，这次接纳就失败。

在[处理器登记顺序](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/kubelet.go#L1013-L1036)里，先找资源分配，再找通用条件复查。顺着[Linux容器管理器的返回值](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/cm/container_manager_linux.go#L747-L749)会找到拓扑管理器。即使用`none`策略，放宽了资源必须靠近哪些处理器的要求，[分配动作仍要执行](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/cm/topologymanager/scope.go#L138-L158)。设备管理器可以在这里替`engine`选好八张具体的卡，把插件的答复留到创建容器时使用。**选完卡，后续接纳检查仍可能失败，应用进程也还没有启动。**

## 调度器看到八张，为什么kubelet只找到七张

在首次提交r1的过程中插入一次故障。假设H机原先的八张卡都健康、未分配。就在调度器选好H机后，插件把第八张卡报告为不健康，本机设备管理器在第一次选卡前收到了这条消息。下面的先后关系是为了模拟时间差，线上还可能遇到别的顺序。

|按发生顺序读|控制面已知的信息|H机本地已知的信息|
|---|---|---|
|调度器通过过滤|上次上报八张，满足r1|八张健康|
|健康清单更新|节点对象还保留旧数字|七张健康，另一张仍在机内|
|绑定写入成功|r1已指向H机|接到绑定，要给`engine`找八张|
|本机尝试分配|绑定记录仍在|健康设备只剩七张，接纳失败|

这里有两条各自传递的消息。节点把可分配总量报给API，调度器从API获知变化。另一边，调度器写入的绑定也经由API抵达节点。两条消息没有约定谁一定先到，绑定请求也没有锁住八张卡的健康状态。

看[健康集合与数量检查](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/cm/devicemanager/manager.go#L661-L667)。本题要求8、可选7，设备管理器就在本机返回错误，连这七张也不会交给`engine`。沿这条普通错误路径，[接纳结果](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/cm/admission/errors.go#L47-L61)可能写着`UnexpectedAdmissionError`。这个名称能涵盖多种分配错误，要继续读消息中的资源名、所需数和可用数，再和同期健康清单核对。如果只知道少一张，还要排除设备已被占用的可能。

[rejectPod](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/kubelet.go#L2394-L2403)记录警告并把失败状态交给状态管理器。等ReplicaSet发现少了一个有效副本，它可以创建新UID的Pod。此时A机还有四张可申请，H机健康总量只剩七张。即便旧申请已经全部释放，新Pod仍会等。它接下来走的是[第04节的调度队列](04-调度与八卡分配.md)。回到健康的H机，接纳通过之后，才轮到下面的工作循环。

## 为什么一个Pod需要反复同步

假如同一时刻到来两条通知，一条说清单更新了，另一条说旧容器退出了。若两条通知分别拉起一个新进程，就可能给同一份工作启动两套模型。看[Pod工作循环的实现](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/pod_workers.go)时，先找`UpdatePod`里按UID区分的通知通道，再找`pendingUpdate`。同一Pod由对应的处理循环串行推进，未处理的普通变化可以合并，终止请求还有单独的状态约束。不同Pod可以分别推进。

这个循环由Go运行时调度，不需要为每个Pod永久占一个CPU核。它拿到新状态后会比较两件事，清单想要什么，节点上实际有什么。已经在运行且符合要求的容器可以保留。网络环境损坏、容器退出或正在终止，处理动作各不相同。

|触发下一轮工作的原因|这轮已经知道什么|还要查哪一件事|
|---|---|---|
|首次收到绑定的Pod|需要一个应用容器|节点是否能接纳，所需目录和卷是否可用|
|运行时报告容器退出|旧进程已经停止|依照重启策略和退避状态，何时允许新尝试|
|就绪探针失败|服务接流条件变化|本例就绪失败本身不触发重启，若同时重启还需另查原因|
|API要求删除|目标变成终止|进程是否已经退出，哪些资源还在收尾|

[kubelet的通用生命周期事件生成器](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/pleg/generic.go)会定期询问容器运行时，比较前后两次看到的状态，把变化交给同步循环。这个机制常缩写成PLEG。若开启基于事件的实现，发现变化的途径会不同。无论哪种，应用退出、本机发现、[状态管理器](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/status/status_manager.go)把新状态写回API，都有各自的时刻。一次查询不一定刚好看到最新一步。

## 两个同名的SyncPod隔着一次等待

先在`kubelet.go`中找`SyncPod`。这里会准备Pod使用的控制组和目录，再调用`WaitForAttachAndMount`等待卷就绪。本例有两处挂载，一处把模型交到`/weights`，另一处给进程提供`/dev/shm`。后台的卷管理工作可以提前进行，这里只画出本轮向下执行前必须通过的检查。

**图2　外层准备节点条件，内层选择容器动作**

```mermaid
flowchart TD
A["外层同步Pod"] -->|准备本机资源| B["检查所需卷"]
B -->|等待失败| C["记录挂载失败并返回"]
B -->|卷可用| D["登记探针等准备工作"]
D -->|调用运行时管理器| E["内层同步Pod"]
E -->|已有可用沙箱| F["核对应用容器"]
E -->|缺少可用沙箱| G["创建新的沙箱"]
G -->|环境准备成功| F
F -->|需要启动| H["准备镜像和进程配置"]
F -->|符合要求| I["保留现有容器"]
```

再打开[运行时管理器的SyncPod](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/kuberuntime/kuberuntime_manager.go)。它会计算沙箱、已有容器和目标之间的差异。Pod沙箱（PodSandbox）是一组容器共用的运行环境，里面可以先有网络，暂时没有模型进程。对于本节的新Pod，若上一层等待卷就已经失败，本次尝试就到不了创建沙箱这一步。看到没有Pod地址，贸然去改网卡就找错了地方。

看见`probeManager.AddPod`也不要急着判断探针已成功。登记工作和探针拿到第一份有效应答之间，还隔着下面一整段启动过程。

## 容器运行时接口究竟传递什么

容器运行时接口（CRI）把kubelet与具体实现分开。在[接口定义](https://github.com/kubernetes/kubernetes/blob/v1.34.0/staging/src/k8s.io/cri-api/pkg/apis/runtime/v1/api.proto)里找两个服务。`RuntimeService`管理沙箱和容器生命周期，`ImageService`负责镜像查询与拉取。它们通过本机的远程过程调用机制gRPC交换结构化消息。本例由containerd的CRI插件接收调用，kubelet无须拼接一条`docker run`。

|沿首次启动读接口|带去什么|成功后能继续做什么|
|---|---|---|
|`RunPodSandbox`|Pod身份、命名空间与网络等配置|拿到沙箱标识，后续指定在哪个环境下建容器|
|`ImageStatus`，需要时`PullImage`|应用镜像引用|取得可用镜像，本例`IfNotPresent`允许本机已有时复用|
|`CreateContainer`|沙箱标识、入口、参数、挂载和设备等配置|拿到本次应用容器标识|
|`StartContainer`|刚才得到的容器标识|请求启动任务，之后还要看进程与服务状态|

为避免把“创建”读成同一个动作，先跟一次[沙箱请求](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/kuberuntime/kuberuntime_sandbox.go)进入[containerd的RunPodSandbox](https://github.com/containerd/containerd/blob/v1.7.25/pkg/cri/server/sandbox_run.go)。在普通Linux网络分支中，运行时先确保沙箱镜像可用，建立独立网络命名空间，调用网络插件为它配置连通性，再启动维护这套环境的小进程，常见镜像叫pause。应用稍后加入相应网络视图。应用进程退出后，沙箱仍可继续存在。也不要由此推断两个容器默认共享进程号空间，网络和进程号的共享选项不同。

**图3　同一Pod里，沙箱和应用分两次准备**

```mermaid
flowchart TD
A["请求新沙箱"] -->|准备沙箱镜像| B["建立网络命名空间"]
B -->|调用CNI| C["给沙箱配置网络"]
C -->|启动维护进程| D["沙箱可用"]
D -->|核对应用镜像| E["组装引擎配置"]
D -->|提供沙箱标识| F["创建应用容器记录"]
E -->|携带挂载和设备配置| F
F -->|请求启动| G["创建并启动运行时任务"]
G -->|执行入口| H["vLLM解析参数"]
```

接着看[应用容器的启动函数](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/kuberuntime/kuberuntime_container.go)。它先确认应用镜像，再准备容器配置。镜像查找失败可能发生在网络已经配好之后。对照containerd的[CreateContainer](https://github.com/containerd/containerd/blob/v1.7.25/pkg/cri/server/container_create.go)与[StartContainer](https://github.com/containerd/containerd/blob/v1.7.25/pkg/cri/server/container_start.go)，前者登记容器，后者才出现`NewTask`和`task.Start`。沿这条分支到shim和runc，就能接回[Docker进阶的两次握手](../Docker与八卡推理容器/03-containerd与runc.md)。底层可以共用，外面的调用入口不同。

## 日志又从加载第一片权重开始，谁重启了谁

假设r1后来已经在H机成功回答过请求。几分钟后，模型又从第一片权重开始加载。先找上一次的Pod UID，再看沙箱和应用容器的标识。在[运行时管理器的动作判断](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/kuberuntime/kuberuntime_manager.go#L996-L1014)里，沙箱是否需要重建会影响后续所有容器。若沙箱可用，[应用退出后的检查](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/kuberuntime/kuberuntime_manager.go#L1114-L1120)还会单独判断是否应重启应用。本例Deployment的Pod按`Always`策略处理。

**图4　三次独立故障，分别从哪一步恢复**

```mermaid
flowchart TD
A["原Pod还有效"] -->|只退出了应用| B["沿用原沙箱"]
A -->|沙箱失效| C["准备新沙箱"]
B -->|允许重试| D["重建应用容器"]
C -->|重新配置网络| D
E["原Pod已经失败"] -->|副本不足| F["控制器补新Pod"]
F -->|重新调度| G["目标节点重新接纳"]
```

|两次采样相比|能解释这次重新加载的过程|还要验证什么|
|---|---|---|
|Pod UID与沙箱标识相同，容器标识变了|应用被重新创建，原网络环境仍在|上一次退出原因、重启退避和新容器的设备可见性|
|Pod UID相同，沙箱和容器标识都变了|同一个Pod在原节点上重建运行环境|新一轮网络配置、实际地址和就绪时间|
|Pod UID也变了|已经换了Pod，即使仍在H机也要重新分配|所属副本组、新绑定与本轮设备记录|

沙箱标识要从授权的节点运行时记录查。普通的Pod状态足够先区分是否换了Pod或容器。两次采样之间如果缺少中间过程，只能确认身份变化，不能仅凭新标识断定故障原因。

## 读一行状态，能走到哪一步

在有权读取教学命名空间的环境，用下面的[字段查询](https://kubernetes.io/docs/reference/kubectl/generated/kubectl_get/)只提取本例关心的状态。多个副本并存时每行各自对应一个Pod。现场应先核对实例身份和修订，不能把两行当成同一实例的前后状态。

```bash
(
  fields='REV:.metadata.labels.revision,UID:.metadata.uid,NODE:.spec.nodeName'
  fields="$fields,PHASE:.status.phase,REASON:.status.reason"
  fields="$fields,WAIT:.status.containerStatuses[*].state.waiting.reason"
  fields="$fields,READY:.status.containerStatuses[*].ready"
  fields="$fields,RESTARTS:.status.containerStatuses[*].restartCount"
  fields="$fields,CONTAINER:.status.containerStatuses[*].containerID"
  kubectl get pods -n infra-lab -l app=lesson -o "custom-columns=$fields"
)
```

|合成观察|当前能确认的事|下一步|
|---|---|---|
|已绑定，`Failed`，Pod原因是`UnexpectedAdmissionError`|节点接纳出错，可能还没有容器状态|看Pod消息与同一UID的事件，找具体分配失败的资源|
|已绑定，`Pending`，同期有`FailedMount`|本次卷准备没有走通|查卷名、驱动和目标挂载|
|沙箱条件为真，应用容器在`ImagePullBackOff`|沙箱已可用，应用镜像拉取处在退避中|核对镜像引用和较早的拉取错误|
|`Running`，容器就绪为假|至少需要再看应用和探针|核对模型初始化进度及健康响应|
|重启数增加，等待原因是`CrashLoopBackOff`|容器反复退出后在等重试|查上一次终止状态与最早的错误|

[Pod阶段](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/)只概括生命周期。退避原因与阶段来自不同字段。若集群提供`PodReadyToStartContainers`，它的[判断条件](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/status/generate.go)关注是否已有配置好网络的可用沙箱。值为真时，八卡通信仍然可能尚未开始。没有这个条件时也不能擅自把它填成假。

**练习**　H机已经记录了八张卡的分配，模型卷还在等待，应用没有日志。另有人建议把启动探针容忍时间翻倍，能解开当前等待吗？

**答案**　不能。这个新Pod还没有走到启动应用的步骤，此时增加探针的失败次数不会让卷更早可用。先沿[模型卷的准备过程](06-CSI与模型卷.md)找最后一项已完成的动作，再看[八张卡的分配结果](07-GPU设备插件.md)什么时候真正进入容器。
