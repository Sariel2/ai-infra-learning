# Gang Scheduling为什么要等两个Pod

A机的八张卡已经空出来，H机还有一张卡被占着。现在提交一份同步训练任务，需要两个Pod，每个Pod占满一台八卡服务器。假如第一个Pod先拿走了A机，20分钟后第二个Pod才能进来，这20分钟训练走了几步？

我们限定为固定16个进程的DDP训练。没有第二台机器，就不能完成第一次全组梯度同步。第一个Pod也许能提前拉取镜像、读取数据，甚至开始会合，但在它独占八张卡的20分钟里，至少有160个GPU分钟没有产出一次完整的训练更新。如果程序更早超时，实际占用要按当时的记录重算。

## 两个团队怎样把16张卡一起等住

先拿掉H机上那张被占用的卡，让两台机器都能空出8张。两个团队各提交一个双机任务。下面是按单个Pod逐个调度时可能发生的一种结果。

|时刻|A机|H机|可以开始全组训练的作业|
|---|---|---|---|
|开始时|空闲8张|空闲8张|两个作业都在等|
|先给甲一个Pod|甲占8张|空闲8张|没有|
|再给乙一个Pod|甲占8张|乙占8张|没有|
|甲乙的第二个Pod都到了|没有剩余整卡|没有剩余整卡|仍然没有|

卡已经全部分给了作业，两个团队却都等不到伙伴。应用超时或平台回收能改变局面，单靠继续等资源未必有进展。如果先替甲寻找两个同时可行的位置，就有机会让甲完整运行、结束释放，然后再轮到乙。这是成组调度要解决的问题。

这里的“组”由作业语义决定。两个用于批量图片处理的Pod可以各算各的，只有一个位置时先启动一个也有收益。固定规模的同步训练要求一组进程共同参加约定的操作，少人则无法完成。不要仅凭任务有多个副本就推断它要成组。

## 谁把作业的最低要求告诉调度器

本课选用Volcano v1.16.0的Job和PodGroup说明实现。假设已部署对应控制器、调度器、准入组件与CRD，目标队列开放，调度配置启用成组检查。课堂作业只有一种任务，名字叫worker。下面只摘取与数量有关的字段。

```yaml
spec:
  schedulerName: volcano
  queue: training
  minAvailable: 2
  tasks:
    - name: worker
      replicas: 2
```

- `replicas: 2`要求产生两个worker副本。每个Pod中的训练容器另行请求8张整卡。
- `minAvailable: 2`把这份作业的最低成员数设为两个。它数Pod。把这里填成16，会要求一个只有两个副本的作业凑出16个成员。
- `schedulerName`指向负责调度这批Pod的调度器。检查实际产生的Pod是否仍由它负责。集群里能查到Volcano的资源定义，并不能保证作业真的走了这套策略。

[Volcano Job](https://volcano.sh/docs/v1.16.0/concepts/volcanojob/)表达作业目标。[PodGroup](https://volcano.sh/docs/v1.16.0/concepts/podgroup/)将相关Pod放在一起，供调度器读取成员约束和组状态。核对对象时注意字段名，作业一侧常读`minAvailable`，组对象一侧看`minMember`。还要看任务级别的最低要求。多角色作业如果只规定“任意两个成员”，可能凑到两个worker却没有必需的协调进程。

## 调度器内部，先试放，再判断能否提交

![调度会话怎样从作业缓存走到资源分配和绑定](https://volcano.sh/assets/images/scheduler-564504b1f503d4004c952b7d7e266c62.PNG)

Volcano调度器总览原图 · 调度会话怎样从作业缓存走到资源分配和绑定　[看原图](https://volcano.sh/assets/images/scheduler-564504b1f503d4004c952b7d7e266c62.PNG) · [出处](https://volcano.sh/docs/v1.16.0/scheduler/overview/)

看图左边，一个Job下面有PodGroup和一叠Pod。调度器把观察到的信息汇入Cache，按作业组织，再把作业和节点信息带入一次调度会话。图中间有一列动作。先找allocate，再沿向左的箭头读到`if JobReady`。右侧Gang插件能参与判断。图里还画了抢占和回收等动作，现场是否启用要读调度器配置。

用开头“8加7”的条件走一次。假设暂不考虑抢占、正在释放的设备或其他待启动任务。调度器给第一个worker试找位置，A机符合。把它临时计入后，A机剩0张，H机剩7张。第二个worker在任何一台上都放不下。这一轮只有一个可用成员，达不到2，不能把第一个试放结果当成已经交给kubelet的Pod。

等H机那一张确实释放，控制器和调度器观察到新的资源状态，再尝试分配。若两个副本的CPU、内存、标签、污点等条件也满足，才有机会把整组结果交给后续绑定流程。

想从源码验证，按这个顺序读同一个版本。

1. 在[gang.go](https://github.com/volcano-sh/volcano/blob/v1.16.0/pkg/scheduler/plugins/gang/gang.go)找`AddJobReadyFn`。看作业、任务和子组条件怎样组合，注意这里的Ready是调度器判定。
2. 在[allocate.go](https://github.com/volcano-sh/volcano/blob/v1.16.0/pkg/scheduler/actions/allocate/allocate.go)找`JobReady`、`Commit`和`Discard`。试着指出什么时候才提交临时安排。进一步搜索`JobPipelined`，看看预期将释放的资源为什么需要单独处理。
3. 回到[插件说明](https://volcano.sh/docs/v1.16.0/scheduler/plugins/gang/)，核对本次调度启用了哪些动作和插件。只在源码里找到某条分支，不能证明现场运行过它。

## 成组成功以后，为什么只看到一个Pod在运行

![调度会话的临时分配与集群中的运行状态](https://volcano.sh/assets/images/status-DAG-5b161a1d832d895838d1c346031f6778.png)

Volcano的PodGroup文档原图 · 调度会话的临时分配与集群中的运行状态　[看原图](https://volcano.sh/assets/images/status-DAG-5b161a1d832d895838d1c346031f6778.png) · [出处](https://volcano.sh/docs/concepts/podgroup/)

先看左上角的图例。绿色表示会话内状态，橙色属于缓存，蓝色对应集群里的状态。沿中间横线读，Allocated后面还有Binding、Bound和Running。再看Allocated下方，作业还不满足要求时，可以退回Pending。这也解释了为什么在Pod的`status.phase`里找不到一个叫Allocated的阶段。

调度阶段满足成员门槛，后续仍要分别向API Server提交绑定，并由各节点独立准备容器。第二次绑定可能失败。镜像可以在A机上早已缓存，在H机却一直拉不下来。某个节点还可能因为[NUMA对齐](10-从机架到NUMA怎样安排GPU和网卡.md)拒绝接纳。即使两个Pod都已Running，只要一个进程选错卡，16人的通信组仍可能一直等。

因此看故障时先给“同时”加上范围。最低成员条件约束调度决策。进程会合负责确认参加者。训练代码中的集合操作还要等大家以相同顺序参加。三处都可能等待，各自的超时与恢复方式也不同。

## 队列、配额和成组检查，谁先把任务挡住

下面四次都尝试提交相同的两个八卡Pod，只改变一个条件。观察的是最先缺失的证据，具体控制器会在何时创建Pod取决于平台实现。

|变化|可能看到的现象|下一步查什么|
|---|---|---|
|命名空间只剩8张GPU请求额度|作业对象存在，控制器创建另一个Pod被拒绝|作业事件和ResourceQuota的实际用量|
|队列没有足够额度且不能借用|作业在等待，节点看起来很闲|所属队列、组状态和准入原因|
|队列允许，两机却是8加7|最低成员数无法满足|逐台扣除已分配请求，再重放筛选|
|两个Pod都绑定，其中一个启动失败|集群侧已经有节点名|节点准入、挂载、镜像、运行时及退出原因|

注意三个容易混用的系统。K16讲过[Kueue的Workload准入](../../02-知识点/K16-队列与拓扑调度.md)，本例不把它假设成Volcano的前置步骤。Kubernetes本身也有[成组调度机制](https://v1-36.docs.kubernetes.io/docs/concepts/scheduling-eviction/gang-scheduling/)，在这里引用的v1.36文档中仍要检查特性开关、PodGroup API与调度插件。不同实现的API组、对象名与字段都需要独立确认。普通Job上只写`parallelism: 2`，不能取得本例的保证。

**自测。** 把门槛改成1，两个Pod是不是就更容易一起训练了？现在只要一台机器就能满足最低条件，第二台何时到位却没有保证。若应用仍固定需要16人，等待很可能只是从调度队列移到了已经占卡的进程里。
