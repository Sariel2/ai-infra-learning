# 集群进阶06　模型卷明明已经Bound，为什么还在等挂载？

H机拿到了一个八卡推理Pod。模型的持久卷声明`lesson-weights`显示`Bound`，Pod却有`FailedMount`事件。值班同事说，应该给磁盘提速，八张H200一起读文件肯定慢。先看[上一节的两个SyncPod](05-kubelet与CRI.md)。假如这一轮连应用容器都没创建，谁会在读模型分片？

先把“模型可以用了”拆成三个可观察的动作。控制面把存储申请配给了某个卷。H机把这个卷准备到了Pod能用的位置。应用进程实际打开了约定版本的文件。三件事由不同组件完成，上一件成功，下一件仍可能失败。

## 从程序里的路径倒推到存储后端

vLLM入口只收到`serve /weights`。它没有收到持久卷声明的名字。假如现在允许你把一条路径沿着配置反向追踪，第一步要找容器的`volumeMounts`。那里写着目标路径和一个短名字`model`。再到同一个Pod的`volumes`里找这个名字，才能找到声明。

**图1　从同一份Pod清单追出两种完全不同的卷**

```mermaid
flowchart TD
A["引擎容器的挂载清单"] -->|权重路径| B["卷名model"]
A -->|共享内存路径| C["卷名shm"]
B -->|查同一Pod的卷| D["持久卷声明"]
D -->|查已经绑定的对象| E["持久卷"]
E -->|驱动名和卷标识| F["远端模型目录"]
C -->|查同一Pod的卷| G["内存型临时卷"]
G -->|由节点准备| H["该Pod的共享内存"]
```

|从哪里开始找|本例沿哪一项继续|谁能解释这一项|
|---|---|---|
|`/weights`|挂载名`model`对应声明`lesson-weights`|Pod模板决定哪个容器能从哪条路径看到卷|
|持久卷声明（PVC）|`spec.volumeName`指向持久卷（PV）|命名空间`infra-lab`里的申请，与集群范围的卷建立绑定|
|PV|`spec.csi.driver`和`volumeHandle`|驱动名选择实现，卷标识交给该实现识别后端对象|
|`/dev/shm`|挂载名`shm`对应内存型`emptyDir`|该Pod的临时空间，与权重声明无关|

卷标识不是容器里可以打开的路径。把同一个PV换挂到另一个目录，后端存的字节可以完全不变，原来的程序却会因为找错路径而报错。反过来，程序参数始终写`/weights`，声明指向的具体文件内容也可能不同。校验模型修订还要看索引、分片和预先确认的摘要。

容器存储接口（CSI）规定了编排系统和存储驱动如何约定这些动作。读[CSI规范](https://github.com/container-storage-interface/spec/blob/v1.11.0/spec.md)时，留意每个动作在哪台机器上发生，以及它需要哪些前提。规范允许不同实现选择不同能力。每个卷都走一遍“创建磁盘、挂到主机、格式化”的想象，在本例就会多出好几步。

## 调度时为什么还得查一个已经绑定的卷

首轮A机八张A100已有四张被申请，H机八张H200都可用。假定模型卷已经绑定，后端支持两个节点同时只读访问，两个节点也都满足这个卷的位置要求。现在只动一个条件，把PV的位置要求改成只允许A机。请用手指分别沿表中的两列找一台机器。

|假设位置只允许A机|能否再容纳一个八卡Pod|PV的节点条件是否满足|能把这个Pod放上去吗|
|---|---|---|---|
|A机|还剩四张，不能|能|不能|
|H机|八张都可用，能|不能|不能|

这次阻塞发生在完成Pod绑定之前。PVC仍可显示`Bound`，调度器却找不到同时满足两种约束的节点。这里改的是纸上条件。真实环境中不能靠改标签让一个物理上不可达的卷突然可用。

沿Kubernetes v1.34.0的[VolumeBinding调度插件](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/scheduler/framework/plugins/volumebinding/volume_binding.go)读，`PreFilter`先区分已绑定、需要立即绑定和允许延迟绑定的申请。`Filter`对每个待选节点检查卷约束。[卷绑定器](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/scheduler/framework/plugins/volumebinding/binder.go)中的`checkBoundClaims`会检查已经绑定的PV与当前节点是否匹配。全部都已绑定时，`PreBind`无须再为这批卷发起绑定。

若换成尚未绑定、允许`WaitForFirstConsumer`的[存储类](https://kubernetes.io/docs/concepts/storage/storage-classes/)，选择卷或请求供给卷时可以结合Pod的调度位置。调度插件在需要时先在本地缓存假定选择，随后在绑定Pod之前推进并等待卷绑定。当前练习的绑定早已完成。不能因为这次没看到新建卷的记录，就判断驱动没有工作。

## 把卷交到节点，再交到Pod

回到原题。H机已满足位置和数量要求，Pod已绑定。节点上的存储驱动通常伴随一个[注册组件](https://kubernetes-csi.github.io/docs/node-driver-registrar.html)。它帮助驱动向kubelet登记服务入口。看[驱动注册实现](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/volume/csi/csi_plugin.go)中的`RegisterPlugin`，kubelet会记录入口，向节点驱动查询节点信息。以后发起节点侧存储请求时，kubelet可以根据驱动名找到相应的本地服务。

**图2　是否需要控制面把卷交到H机，取决于驱动**

```mermaid
flowchart TD
A["Pod绑定到H机"] -->|检查驱动要求| B["需要附着吗"]
B -->|需要| C["控制器创建卷附着对象"]
C -->|外部附着组件观察到| D["请求后端允许节点使用卷"]
D -->|附着结果已确认| E["节点侧可以继续准备"]
B -->|明确跳过| E
E -->|按驱动能力| F["准备Pod的卷目录"]
```

假如后端需要附着，控制面要先建立卷和节点之间的使用关系。常规控制器路径下，Kubernetes的[CSI附着实现](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/volume/csi/csi_attacher.go)创建`VolumeAttachment`对象，[external-attacher](https://kubernetes-csi.github.io/docs/external-attacher.html)观察到它后，调用驱动控制器侧的`ControllerPublishVolume`并反馈状态。举例来说，后端可能要让指定节点能够访问某个块设备。成功后，容器里的`/weights`依然可能没有准备好。

本题的共享文件存储先假设[驱动对象](https://kubernetes-csi.github.io/docs/csi-driver-object.html)明确给出`attachRequired=false`。这样就不必等上面那份附着对象。若只知道“这是共享存储”，还不能据此跳过检查。找不到驱动对象与显式声明不需要附着，也要分别判断。

节点侧还有一个独立的选择。驱动可以声明支持先在节点上准备一次卷，然后为不同使用者分别提供目标目录。把这一步叫做`NodeStageVolume`。最后把卷交到当前Pod的目标位置，叫做`NodePublishVolume`。这里的目标位置在节点上。运行时再按照容器配置，把这个位置接进容器的挂载视图。

**图3　同一个卷为什么可能出现两个路径**

```mermaid
flowchart TD
A["检查节点驱动能力"] -->|支持分阶段准备| B["准备节点级暂存路径"]
A -->|不支持| C["直接准备Pod目标路径"]
B -->|暂存已就绪| C
C -->|节点驱动发布成功| D["卷管理器记录Pod已挂载"]
D -->|所需卷都已就绪| E["生成容器运行配置"]
E -->|运行时建立挂载| F["容器看到只读权重目录"]
F -->|程序打开索引| G["开始验证实际文件"]
```

|控制面需要附着吗|节点支持暂存吗|首次使用这个卷时要查哪些成功记录|
|---|---|---|
|需要|支持|控制面附着、节点暂存、Pod目标路径发布|
|需要|不支持|控制面附着、目标路径发布|
|不需要|支持|节点暂存、目标路径发布|
|不需要|不支持|直接查目标路径发布|

看[节点级准备](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/volume/csi/csi_attacher.go)里的`MountDevice`，再看[面向Pod的发布](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/volume/csi/csi_mounter.go)里的`SetUpAt`。前者会根据能力判断是否需要暂存。后者交给节点驱动的参数里有目标路径、只读要求，以及需要时的暂存路径。暂存的含义取决于驱动，不能据此断言48GiB权重已经完整复制到本地磁盘。

再对照[kubelet组装挂载的代码](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/kubelet_pods.go)。`makeMounts`会把主机侧源路径、容器内目标路径和只读属性一起交给后续配置。练习清单在引用声明和给容器挂载时都选了只读。PV的[访问模式](https://kubernetes.io/docs/concepts/storage/persistent-volumes/)用于匹配与声明能力，不能仅靠它证明所有访问者都无法改写后端文件。

## 收不到成功回复，为什么还可以再做一次

设想H机的驱动已经把目录准备好，恰在回复前进程中断。kubelet只知道没拿到成功结果。若再次调用就多挂一层，重复几次以后卸载会变得难以判断。CSI要求`NodePublishVolume`具有幂等性。同一卷已在同一目标路径按兼容能力和只读设置发布时，再次执行应能成功返回。换了卷或改变访问条件，就不能套用这个结论。

**图4　两份清单决定kubelet是在等，还是能继续**

```mermaid
flowchart TD
A["Pod需要模型卷和临时卷"] -->|列出期望| B["需要两项"]
C["节点已确认的挂载"] -->|当前记录| D["只有临时卷"]
B -->|逐项核对| E["缺模型卷"]
D -->|逐项核对| E
E -->|后台继续协调| F["驱动确认目标路径"]
F -->|更新实际记录| G["两项齐全才放行"]
```

[卷管理器](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/volumemanager/volume_manager.go)里的`verifyVolumesMountedFunc`会逐项查当前Pod预期的卷名，缺一项就不能按成功返回。真正发起操作的是[后台协调循环](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/kubelet/volumemanager/reconciler/reconciler_common.go)和[挂载操作实现](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/volume/util/operationexecutor/operation_generator.go)。所以要先读错误里的卷名。`shm`准备失败与`model`准备失败，最后都可能表现为应用没起来。

## 实战　同一节点上两份Pod要准备几次

为了只计算存储动作，另取两个教学Pod，去掉八卡限制。它们在H机使用同一个共享PV，目标路径不同，驱动支持节点暂存。两者有一段使用时间重叠。初始节点上没有该卷，结束后没有别的使用者，忽略失败重试。

|观察时刻|H机仍在使用的节点级暂存位置|仍在使用的Pod目标位置|
|---|---|---|
|第一份开始使用|1|1|
|第二份也开始使用|1|2|
|第一份完成清理|1|1|
|第二份也完成清理|0|0|

第一份结束时，只能撤掉它自己的目标发布。其余使用者仍在读取，不能提前清掉节点暂存。根据CSI规范，全部对应的`NodeUnpublishVolume`成功后才允许`NodeUnstageVolume`。如果两个Pod分别在A机和H机，且两机都是首次使用，同一时间就需要在各自节点上准备一处暂存。这里算的是所需位置与成功状态，不能把表格当成实际调用次数。

在有读取权限的练习环境中，下面两行只检查申请状态和Pod声明的挂载，不读取文件内容。

```bash
kubectl get pvc lesson-weights -n infra-lab \
  -o custom-columns='PHASE:.status.phase,MODE:.spec.volumeMode,ACCESS:.spec.accessModes[*]'
kubectl get pods -n infra-lab -l app=lesson \
  -o jsonpath='{range .items[*].spec.containers[*].volumeMounts[*]}{.name}{" "}{.mountPath}{" "}{.readOnly}{"\n"}{end}'
```

**练习**　声明已绑定，清单有`model /weights true`，而启动日志明确显示vLLM已读到索引，打开第3个分片时报找不到文件。先查哪里？

**答案**　两条查询只交代声明与配置。应用读到了索引，才证明当前进程能访问那个文件。先确认日志和挂载来自同一实例，再核对索引列出的文件、挂载的修订与实际目录。不要直接用磁盘带宽解释缺失文件。接下来去看[GPU设备插件](07-GPU设备插件.md)，找出为什么这些文件还没打开，H机就已经记下了八个设备。
