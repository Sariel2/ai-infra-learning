# 集群调度05　离线任务借走两张A100，微调回来就能要回吗？

H机的八张H200一直给vLLM做推理。A机有八张A100，平台约定微调和离线评测各有四张额度。上午没有人做微调，离线团队先跑了一个四卡作业，又跑了一个两卡作业。午后，一份四卡LoRA作业提交上来。它排在微调队列的第一位，为什么还得等？

先写下三个数。微调团队名义上有4个名额，A机实际只剩2张，离线团队用了6个名额。**要让微调开跑，需要另外两张卡。要让这两张卡回来，还得有人有权收回，而且占用它们的作业真的退出。**

## 沿着一份Job找出谁在记账

沿用[Kueue v0.15.2](https://github.com/kubernetes-sigs/kueue/releases/tag/v0.15.2)和该版的`v1beta2`接口。这里单独练习原生Kubernetes Job集成，不启用上节拓扑放置、部分准入或公平共享算法。假设本例队列和对应命名空间都已配置好，CPU、主机内存和存储足够。推理Deployment位于队列之外，两个批作业队列只能使用A机整卡。

四卡LoRA作业由一个Pod完成。以下只摘录Job的队列入口和暂停字段，容器另有`nvidia.com/gpu: 4`的资源声明。平台已创建名为`tune-normal`的作业优先级类，值为50。

```yaml
metadata:
  namespace: tune
  labels:
    kueue.x-k8s.io/queue-name: daily
    kueue.x-k8s.io/priority-class: tune-normal
spec:
  suspend: true
```

暂停时，Job对象可以先存在，Job控制器暂时不创建本次运行的Pod。[Kueue的Job控制器](https://github.com/kubernetes-sigs/kueue/blob/v0.15.2/pkg/controller/jobs/job/job_controller.go#L273-L309)读取Pod模板和数量，形成一份Workload里的PodSet。Workload是这次申请的计量单位。十六个训练进程挂在两个Pod里时，看的是两个Pod的资源申请，不能把每个进程再记成一个Pod。

**图1　两个团队都填daily，额度却记到不同队列**

```mermaid
flowchart TD
A["微调命名空间的Job"] -->|生成申请| B["四卡微调Workload"]
B -->|查本命名空间| C["微调入口daily"]
D["评测命名空间的Job"] -->|生成申请| E["离线评测Workload"]
E -->|查本命名空间| F["评测入口daily"]
C -->|指向| G["微调ClusterQueue"]
F -->|指向| H["评测ClusterQueue"]
G -->|参与共享| I["同一个Cohort"]
H -->|参与共享| I
```

|沿哪一层找|本例要核对的字段|错一层会怎样|
|---|---|---|
|LocalQueue，命名空间内的入口|在`tune`里找`daily`，读`spec.clusterQueue`|只拿队列名搜索会把另一组同名入口也算进来|
|ClusterQueue，集群级队列|允许哪些命名空间提交、按哪种Flavor记账、能借多少|入口存在，所指的队列仍可能停用或不接受本命名空间|
|ResourceFlavor，资源类别|本例`a100-full`用节点标签约束A100整卡池|两种卡即使用同一个资源名，H200额度也不能补这份缺口|
|Cohort，允许共享额度的一组队列|两个队列的`spec.cohortName`都为`a-pool`|两队分属互不相连的组时，不能按这道题的方式互借|

这里的[ResourceFlavor](https://kueue.sigs.k8s.io/docs/concepts/resource_flavor/)只把申请约束到资源池。具体设备编号仍由节点侧选定。练习中两队的名义额度相加刚好是8。[Cohort本身若再设配额](https://github.com/kubernetes-sigs/kueue/blob/v0.15.2/site/content/en/docs/concepts/cohort.md#L29-L38)，那是额外提供的额度。再给它填8，会在账上多算一整台A机。

## 借两张，究竟借到了什么

以下是微调ClusterQueue的配置节选。平台已启用出借限制，只摘出GPU相关字段，假设命名空间选择、CPU和内存配额等已另外配置。另一边的评测队列也有4个名额，最多向外借入2个。共享组没有额外配额、其他成员或上级。

```yaml
spec:
  cohortName: a-pool
  preemption:
    reclaimWithinCohort: LowerPriority
  resourceGroups:
    - coveredResources: [nvidia.com/gpu]
      flavors:
        - name: a100-full
          resources:
            - name: nvidia.com/gpu
              nominalQuota: 4
              lendingLimit: 2
              borrowingLimit: 0
```

把字段里的方向翻译成自己的动作。微调队列的`lendingLimit: 2`表示我最多把两个暂时不用的名额借出去。`borrowingLimit: 0`表示我自己没有向别人借入的权限。这两个数可以不同。省略借入上限也和显式写零不同，省略时仍受共享组实际可用量限制。对照[字段定义](https://github.com/kubernetes-sigs/kueue/blob/v0.15.2/apis/kueue/v1beta2/clusterqueue_types.go#L236-L273)。

**图2　评测团队第二份申请到来前，先算一次交集**

```mermaid
flowchart TD
A["微调四个名额都闲着"] -->|最多借出两个| B["本次能提供两个"]
C["评测已用四个"] -->|还可借入两个| D["本次能多要两个"]
B -->|取较小值| E["评测最多再用两个"]
D -->|取较小值| E
E -->|再申请两个| F["额度允许"]
E -->|一次申请三个| G["继续等"]
```

即使A机还空着四张，第二份作业一次要三张也得等。原因可以用[队列快照里的借用判断](https://github.com/kubernetes-sigs/kueue/blob/v0.15.2/pkg/cache/scheduler/clusterqueue_snapshot.go#L142-L155)复算。评测队列原来已用4，再用3就要借3，超过借入上限，也超过对方肯借出的数量。

把第二份申请改成两张。假设每次都等到已准入的作业全部启动或结束，再取下面的稳定截面。微调队列没有闲置的预留。

|取样时刻|评测已预留|评测借入|微调已预留|A机还剩几张|
|---|---|---|---|---|
|四卡评测甲在跑|4|0|0|4|
|两卡评测乙也开跑|6|2|0|2|
|微调申请到达，仍在等|6|2|0|2|
|假设乙已退出、额度已释放，微调尚未补位|4|0|0|4|
|微调成功开跑|4|0|4|0|

最容易多算的是第二行。[ClusterQueue状态](https://github.com/kubernetes-sigs/kueue/blob/v0.15.2/apis/kueue/v1beta2/clusterqueue_types.go#L293-L359)里的`total`已经包含`borrowed`。读到总数6、借入2，评测用的是6。**借用描述队列超过名义额度的部分，没有给某两张物理卡盖上“借来”的印章。**

## 谁决定哪份评测要退出

假设甲的Workload优先级为100，乙为10，微调为50。除了上面的回收规则，其他抢占途径都关闭。读[经典抢占策略](https://github.com/kubernetes-sigs/kueue/blob/v0.15.2/apis/kueue/v1beta2/clusterqueue_types.go#L435-L496)时，先站到即将进来的微调队列这边。

|按顺序判断|本例的答案|
|---|---|
|微调需要借入吗|已用0，再要4，没有超过自己的4个名额|
|同组另一队正在借吗|评测用6，超过4，借了2个同类资源单位|
|本队允许回收吗|`reclaimWithinCohort`为`LowerPriority`，允许对优先级更低的作业发起回收|
|移走谁就够了|乙优先级10，低于50。移走乙，余量从2回到4，甲可以继续|

为什么还要问优先级？若乙的优先级也是50，这条规则不允许微调把它挤走。若回收策略是`Never`，乙优先级再低也不能靠这条规则追回额度。若微调一口气要6张，还会先撞上自己借入上限为零的约束。

**换一道题。** 假设评测只有一个六卡Workload，优先级10。微调还是只缺两张。平台能只停它的两个成员，留下四个继续吗？本例没有弹性缩容，Kueue按整份Workload选择抢占目标。若回收这份六卡任务，退出的是整份。等微调拿走4张，A机还会空4张。值得提前拆成独立任务的，是那些能各自完成、各自保存结果的评测分片。

## 看到驱逐事件后，为什么还要接着等

**图3　从决定回收到新作业真正上卡**

```mermaid
flowchart TD
A["乙的Workload被标记驱逐"] -->|作业控制器响应| B["暂停乙的Job"]
B -->|终止活动Pod| C["核对乙的活动状态"]
C -->|满足释放条件| D["清除乙的预留"]
D -->|重新评估| E["微调预留四个名额"]
E -->|通过要求的检查| F["微调获准运行"]
F -->|恢复Job| G["创建Pod并等待节点"]
```

从[被抢占作业的条件](https://kueue.sigs.k8s.io/docs/concepts/preemption/)里找`Evicted=True`及原因`Preempted`。再读[控制器的处理顺序](https://github.com/kubernetes-sigs/kueue/blob/v0.15.2/pkg/controller/jobframework/reconciler.go#L547-L569)。它先请求停止作业，待集成报告Job不再活跃才清除预留。原生Job的[暂停操作](https://kubernetes.io/docs/concepts/workloads/controllers/job/#suspending-a-job)会终止活动Pod。它不会替程序保存训练状态。评测乙可能重新排队，恢复时能否跳过已经做完的部分，取决于程序如何保存与识别结果。

原生Job集成用[活动Pod数](https://github.com/kubernetes-sigs/kueue/blob/v0.15.2/pkg/controller/jobs/job/job_controller.go#L159-L172)判断作业是否还活跃。活动数归零时，仍要留意正在终止的Pod。假设乙已经停止计入活动数，旧进程还在写出结果。微调即使已经获准，也可能还要等节点上的设备真正释放。别把队列释放的时间戳当成新进程开始计算的时间戳。

假设微调还需要一项存储准备检查。即使名额已归还，也可能看到下面这组先后发生的现象。

|看到的证据|下一步检查|
|---|---|
|`QuotaReserved=True`，`Admitted`还没为真|读Workload的`status.admissionChecks`，判断是否还在等存储侧确认|
|`Admitted=True`，尚未见Pod|看Job是否已解除暂停，再看创建事件、命名空间额度和准入拒绝原因|
|Pod已经出现，节点名仍为空|看节点剩余请求量和实际过滤原因。队列预留与物理释放要分别取证|
|容器开始加载权重|核对装载修订、恢复步数和第一步结果。容器起来并不证明上次进度保住了|

读队列总表时，`flavorsReservation`看已预留，`flavorsUsage`看获准运行的用量。只有这份四卡微调处于第一行时，微调队列可出现预留4、准入0。两列都不能当作GPU利用率。

**只读练习。** 假设两个集群级队列分别叫`tune-cq`和`eval-cq`。在已获授权且安装了本版Kueue的练习集群，可按下面的顺序查。没有集群时，用前面的时间表代替输出。

```bash
kubectl -n tune get localqueue.kueue.x-k8s.io daily -o jsonpath='{.spec.clusterQueue}{"\n"}'
kubectl get clusterqueues.kueue.x-k8s.io tune-cq eval-cq -o yaml
kubectl -n tune get workloads.kueue.x-k8s.io -o yaml
```

第一行先确认入口确实指向`tune-cq`。第二行只比较同一Flavor下的同一种资源。第三行先按所属Job的唯一标识找到微调申请，再读条件与原因。若只查第三行，能发现微调在等，却看不到另一个队列借了多少。

最后划清职责。这里使用[WorkloadPriorityClass](https://kueue.sigs.k8s.io/docs/concepts/workload_priority_class/)决定队列侧的优先级，不会自动把同样的值写成Pod优先级。批作业队列也不能靠收回A100名额赶走H机上的队列外推理。下一节换用Volcano研究多个成员怎样成组调度，两个例子可以分别成立。
