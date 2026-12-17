# 第06章　提交成功，第二个推理进程在哪里？

同一份`inference`服务，在一台机器上用Docker跑通了。现在希望集群里一直有两份副本，任何一份退出都有人补上。假设已经提交了两副本的Deployment，过了一会儿，客户端只收到了一个副本的响应。去哪儿找第二个进程？

有人会先登录另一台服务器找日志。先别急。两个副本可能都在同一台机器上，也可能第二个Pod根本没有创建。这里把八卡A100和八卡H200分别记作A机、H机，假设两台都是同一集群的工作节点。先用第03章的CPU小程序讨论副本，申请GPU时再换一个条件。所有数量和状态都来自纸面推演。

## 从一条进程记录换到一份对象清单

只管一台机器时，你知道要在哪儿启动哪个进程。换成两台机器，谁先发现进程退出？谁知道另一台还有没有位置？更麻烦的是，两个人都发现故障，各补一份，副本就多了。

Kubernetes把这些决定拆开，让各组件通过API共享记录。控制面是维护集群状态、决定下一步动作的那组程序，工作节点负责运行容器。图中每条线都经过API Server。沿箭头读谁提出请求或发起观察，返回值和状态通知省略了。图按职责分组，无法从图里推断控制面实际放在哪几台机器上。

**图1　谁在读写集群中的记录**

```mermaid
flowchart TD
A["kubectl"] -->|提交清单| D["API Server"]
B["控制器和调度器"] -->|观察与更新| D
C["各节点的kubelet"] -->|观察与上报| D
D -->|读写对象| E["etcd"]
```

`kubectl`是访问集群API的命令行客户端。提交同一份配置时，先确认它选中了哪个集群和命名空间。命名空间给对象的名字划定范围，`infra-lab`和另一个命名空间都可以有叫`inference`的Deployment。节点则属于整个集群。在错误的命名空间里查不到对象，比进程崩溃更容易解释一片空白。

把[集群组件](https://kubernetes.io/docs/concepts/overview/components/)放回这次操作，观察它们各自能做的决定。

|程序|面对的问题|留下的证据|
|---|---|---|
|kube-apiserver|谁发来的请求，有权写吗，对象能接受吗|返回的对象或拒绝原因|
|etcd|控制面重启后，去哪里读回已经保存的对象|由API Server访问的持久化键值记录|
|kube-controller-manager|期望的副本和眼下的副本差多少|它运行的控制器创建或更新下级对象，回写状态|
|kube-scheduler|这个还没分配节点的Pod能放在哪儿|绑定成功后Pod有了节点名，失败时查调度条件和事件|
|kubelet|分给本节点的Pod需要哪些容器在运行|容器状态、重启次数、就绪条件|

有个好用的判断办法。假设把提交清单的终端关掉，谁还记得要维持两份？集群已经保存了这个目标。再想想一条发往模型的HTTP请求。通常它直接走服务网络，不经过这套保存对象的流程。即使控制面一时不可用，已运行的进程和已有转发规则仍可能继续服务。此时新副本能否补上，需要另看控制面是否恢复。

## 一份清单为什么会变出三种对象

看[下一章的完整清单](07-工作负载与配置.md)时，先用手遮住下半页，读上面的名字和`spec.replicas: 2`。`spec`写期望，`status`记录组件最近观察到的情况。这个“2”指希望有两个符合模板的Pod。Pod是Kubernetes一起安排到同一节点的一组容器。本例每个Pod只放一个服务容器。

向API Server提交Deployment时会经过[身份认证、授权和准入检查](https://kubernetes.io/docs/concepts/security/controlling-access/)。认证识别调用方，授权判断能否执行这个操作，准入规则还能根据对象内容补字段或拒绝请求。一次正常的创建请求通过校验并保存后，就可以得到成功响应。此时还没人承诺两个Pod已经启动。

**图2　从副本数追到具体容器**

```mermaid
flowchart TD
A["Deployment"] -->|控制器维护| B["ReplicaSet"]
B -->|创建| C["第一份Pod"]
B -->|创建| D["第二份Pod"]
C -->|绑定后启动| E["容器甲"]
D -->|绑定后启动| F["容器乙"]
```

图上两条“创建”线对应两次单独的Pod创建请求。Deployment控制器先根据Pod模板管理ReplicaSet。ReplicaSet负责维持符合这份模板的副本数量。假设[命名空间配额](https://kubernetes.io/docs/concepts/policy/resource-quotas/)只够创建一个Pod，第二次请求被拒绝，Deployment仍然存在。此时最值得读的是ReplicaSet的创建失败事件。找第二个Pod的调度日志会扑空。

每个Pod创建成功后，调度器就能为它选节点，不用等另一个。调度器也不会因为副本数恰好等于节点数，就保证每台放一个。绑定之后，节点上的kubelet通过[容器运行时接口](04-容器运行时.md)准备执行环境。若未申请GPU，这份CPU程序即使跑在H机上，也没有据此取得任何一张H200的使用权。

有两个Pod都显示`Pending`。第一个没有节点名，条件里写着`PodScheduled=False`。第二个已绑定到H机，容器在等镜像。值班的人只抄了这一列，以为两边都缺卡，申请扩容。即使明天多来一台八卡机，第二个Pod的镜像仍然拉不下来。

容易混淆的地方是“状态”这个词。[Pod的阶段](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/)是对整个Pod的概括，条件逐项记录是否调度、是否就绪等判断。每个容器还有自己的等待、运行、终止状态。`kubectl get pods`的`STATUS`列为了方便人读，会把某些具体原因直接显示出来。要分辨两次故障，打开Pod的YAML分别看`status.phase`、`status.conditions`和`status.containerStatuses`，并把`spec.nodeName`一起记下。

查对象之间的关系时，标签能帮你缩小范围。要证实某个Pod确实来自这次发布，再顺着它的[所有者引用](https://kubernetes.io/docs/concepts/overview/working-with-objects/owners-dependents/)查到ReplicaSet，再由ReplicaSet查到Deployment。除了名字，还要比对`uid`。同名对象删掉重建后会有新的身份。

## 控制器漏掉一次通知，副本还能补回来吗

给同一个ReplicaSet连续发两次“少了一个Pod”的通知。若每收到一条就补一份，副本会从一份变成三份。控制器的工作方式是收到线索后，重新比较期望与观察到的状态，决定是否还需要动作。这个反复比较和调整的过程叫[调谐](https://kubernetes.io/docs/concepts/architecture/controller/)。

在只有一个稳定版本、没有扩缩容或发布并发时，拿两枚硬币代表两个Pod，试着做四轮判断。

|眼下看见的状态|还差几份Pod|该查谁|
|---|---|---|
|甲、乙都在，乙的就绪检查失败|0|看乙的应用和探针。ReplicaSet通常不会因为这一次不就绪就再补一份|
|乙的容器退出，Pod仍在，kubelet准备重启它|0|看乙上一次退出原因，核对重启次数|
|乙的Pod已删除，甲还在|1|ReplicaSet控制器尝试创建丙|
|丙已经建好，仍没绑定节点|0|看调度条件。此时可能还是只有甲能接请求|

如果刚发出创建请求，控制器的本地缓存还没看见新Pod呢？生产实现还要跟踪已发出、尚未观察到结果的动作。拿纸上这道减法自己写个每秒补Pod的脚本，很容易与现有控制器争抢。可以在[ReplicaSet控制器源码](https://github.com/kubernetes/kubernetes/blob/v1.35.0/pkg/controller/replicaset/replica_set.go)里查`SatisfiedExpectations`和`manageReplicas`，看它在哪一步才允许自己再动手。

很多客户端先列出对象，再从这份列表附带的`resourceVersion`开始持续监听变化。监听断开后可尝试从已知位置继续。若服务端已丢弃那段历史，返回`410 Gone`，客户端要重新取当前快照，再继续监听。即使没收到乙消失的那条通知，新快照仍能显示只剩甲。[API的列表与监听规则](https://kubernetes.io/docs/reference/using-api/api-concepts/)也解释了为什么不能把这个版本标识拿来算故障持续了多少秒。

## 动手查一次只剩一份响应的服务

下面的只读命令供已有、获准访问的练习环境使用，未在两台机器上执行。没有集群就直接做后面的读表题。第一条先核对当前环境，确认后再读`infra-lab`。

```bash
kubectl config current-context
kubectl -n infra-lab get deployment inference -o yaml
kubectl -n infra-lab get replicasets -l app=inference
kubectl -n infra-lab get pods -l app=inference -o wide
kubectl -n infra-lab describe replicasets -l app=inference
kubectl -n infra-lab get events --sort-by=.metadata.creationTimestamp
```

以下是四个独立的合成快照。假定同一版本在稳定运行，没有正在终止的Pod。`generation`是这份Deployment的期望配置代次。`observedGeneration`表示控制器最近处理到了哪一代。表中副本数按[Deployment状态字段](https://kubernetes.io/docs/reference/kubernetes-api/workload-resources/deployment-v1/)填写，其中可用副本还要满足最低就绪时长。

|快照|配置代次／已观察代次|期望／现有／就绪／可用|另查到的记录|
|---|---|---|---|
|甲|4／3|2／1／1／1|刚把副本从1调到2|
|乙|4／4|2／1／1／1|ReplicaSet最近一次创建Pod被配额拒绝|
|丙|4／4|2／2／1／1|第二个Pod的节点名为空，调度事件提示资源不足|
|丁|4／4|2／2／2／2|同一条长连接连续请求，应用只报一个副本名|

甲、乙的副本数完全一样，该一起申请加卡吗？

先等甲的状态追上配置代次。若长时间没有变化，检查控制器是否还在处理这份Deployment。乙已明确卡在创建阶段，去核对被拒的是Pod数量、CPU还是别的配额。丙才有理由打开[K16的逐节点筛选表](../02-知识点/K16.md)，即使如此也要先查清缺的是哪种资源。

丁的两个副本都可用。把连接换成多个独立的新连接，再检查[Service列出的后端](08-请求怎样到达Pod.md)。同一条连接上的十次请求，可能只发生过一次后端选择。
