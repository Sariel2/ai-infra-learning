# GPU Operator怎样管理节点组件

一份训练作业需要两台服务器。A机装了八张A100，H机装了八张H200，每台要接一个申请八张整卡的Pod。两台机器在终端里都能列出八张卡，Kubernetes里也都显示Ready。调度器却说只有一台满足GPU要求。下一步该找谁？

先把训练作业放一放。假设H机刚重新装完操作系统。值班同事说“驱动装好了”，他可能已经完成了自己的工作。但要让另一个人只写一份Pod声明就用上GPU，还有三件事要交代清楚。谁把设备数报给节点，谁让容器里的进程拿到设备，谁在节点重装之后把这些组件补回来？

## 一台新节点加入，哪些东西已经在上面

![基础系统镜像和GPU Operator各自覆盖的部分](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/_images/nvidia-gpu-operator-image.jpg)

英伟达GPU Operator概述原图 · 基础系统镜像和GPU Operator各自覆盖的部分　[看原图](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/_images/nvidia-gpu-operator-image.jpg) · [出处](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html)

从下面往上看，Linux之上是容器引擎，再往上是Kubernetes。右边的Gold Master Image指一批节点共用的基础镜像。这里说的镜像用来准备主机，和训练程序打包出来的容器镜像是两个对象。把PyTorch装进训练镜像，不会自动让宿主机多出GPU驱动，也不会让集群知道应该把哪张卡分给它。

最上面的绿色方块写着GPU Operator。可以把Operator理解成一种持续检查实际情况的控制器。管理员告诉它希望集群里有哪些GPU组件、各由谁维护。它通过Kubernetes管理一批对象，让符合条件的节点运行相应组件。要是节点换了，或某个组件没达到预期状态，控制器还会再检查。

这里有两层工作。Operator可以创建或调整DaemonSet。DaemonSet的控制器再负责让每个符合条件的节点运行相应的Pod。比如A机和H机各需要一个设备插件Pod。H机有八张卡，通常也只需这一个Pod去发现和管理它们。别用组件Pod数量反推GPU数量。

## 为什么能发现GPU，仍然可能申请不到

![从发现GPU节点到驱动、容器工具、设备插件和监控组件的检查过程](https://developer-blogs.nvidia.com/wp-content/uploads/2021/01/gpu-operator-workflow.png)

英伟达GPU Operator技术博客图1 · 从发现GPU节点到驱动、容器工具、设备插件和监控组件的检查过程　[看原图](https://developer-blogs.nvidia.com/wp-content/uploads/2021/01/gpu-operator-workflow.png) · [出处](https://developer.nvidia.com/blog/announcing-containerd-support-for-the-nvidia-gpu-operator/)

沿图从左边蓝色小圆读到右下方绿色小圆。两个向上绕回来的箭头写着Validation。设想驱动组件的容器已经运行，内核模块却没能加载，后面的程序就没法正常查询设备。此时容器进程活着和驱动可以工作是两种不同的判断。这张图来自早期containerd支持文章，用来认分工。现行版本里组件的执行先后、检查方式和可选项要看实际部署。

为了缩小范围，给每个组件写一道它能回答的问题。

|问题|主要由谁回答|还缺哪条证据|
|---|---|---|
|这台主机上发现过哪类硬件|节点特征发现NFD查PCI等硬件特征，给节点加标签|发现厂商信息后，仍需确认型号、数量和驱动|
|操作系统能否控制GPU|主机上的驱动，或由Operator管理的驱动组件|驱动工作后，容器里也得能按分配结果访问设备|
|容器创建时怎么接入GPU|NVIDIA Container Toolkit与容器运行时配合准备设备、库和运行时配置|运行时能识别设备，并不能决定哪份作业有权使用它|
|型号、显存和共享模式如何描述|GPU特征发现GFD发布更具体的GPU标签|标签只能用来描述和筛选节点|
|调度器能看到多少GPU资源|Device Plugin将设备清单交给kubelet，后者更新节点状态|还要扣除已承诺给其他Pod的请求|
|硬件和工作负载最近怎样|DCGM采集字段，Exporter把指标提供给监控系统|看到利用率为零，仍要另查分配记录|
|某条运行路径是否真的可用|Validator执行已启用的组件检查或样例验证|本机样例成功不保证双机网络与集合通信正常|

图里NFD和GFD的名字容易记混。以官方文档给出的常见标签`feature.node.kubernetes.io/pci-10de.present=true`为例，10de是英伟达的PCI厂商标识。你只看到这个标签，还不能推断发现的是八张H200。再看到`nvidia.com/gpu.product`表示的产品名，也只多得到一项筛选条件。决定资源数量的是节点状态里的资源项。标签与数量可能更新于不同时间，需要对照同一个节点和最近事件。

## 两台机器的驱动都已预装，Operator还应该做什么

把装机记录拆为三行，分别写主机驱动、容器工具及运行时配置、节点特征发现。每行都要找出负责维护它的人或控制器。A机的基础镜像里有驱动，不意味着H机也采用相同方式。

下面这些名称来自[英伟达安装说明](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/getting-started.html)，用于读懂已有部署。它们是配置项，不需要为了读课去修改集群。

- **两机都由平台预装驱动。** 看平台是否已经承担驱动升级、内核兼容和故障恢复。`driver.enabled=false`表示不通过这项部署去管理驱动。其余设备发现与插件仍可按配置运行。
- **只有A机的驱动由平台维护。** 全局关闭驱动管理也会影响H机。先核对节点级的`nvidia.com/gpu.deploy.driver`、驱动初始化检查和实际运行的Pod。官方方案可在节点级排除驱动安装，有些版本还会检测预装驱动。不要让两个安装流程争着维护同一台机器的内核模块。
- **两机也预装了容器工具。** 还要看当前容器运行时有没有相应配置、需要的设备描述是否可见。仅仅找到一个工具文件不能证明条件满足。`toolkit.enabled=false`把这部分工作留给已有环境。
- **集群已经有NFD。** 核对`nfd.enabled`和已有实例的覆盖范围。已有NFD能提供所需标签时，无需再装一套。先查H机有没有被现有规则排除。

## 看一次控制器为什么会再来检查

对照GPU Operator v25.3.0的[部署参数](https://github.com/NVIDIA/gpu-operator/blob/v25.3.0/deployments/gpu-operator/values.yaml)和[ClusterPolicy控制器](https://github.com/NVIDIA/gpu-operator/blob/v25.3.0/controllers/clusterpolicy_controller.go)。读Go代码时可以先跳过类型定义，找`Reconcile`。ClusterPolicy是这里记录GPU组件期望配置的自定义资源。

1. 找到读取ClusterPolicy的地方。想象把配置里管理驱动的选项关掉。后面的控制器应按新的职责检查，不能再要求每台机器都出现它自己的驱动Pod。
2. 找到`clusterPolicyCtrl.step()`。程序逐项处理状态，把尚未就绪的名称放进`statesNotReady`。如果某一步返回错误，还会记录错误并安排重试。查事件时要找第一个有具体原因的失败项。
3. 找到更新条件和再次排队的分支。代码中的再次排队是控制器将来重新核对这份策略。训练作业在资源队列里排第几，由别的组件负责。

## 回到H机，下一条记录应该看什么

假设已获准只读查看实验集群。先核对当前上下文，只保留本次节点的结果。以下命令不会提交训练。

```bash
kubectl config current-context
kubectl get clusterpolicies.nvidia.com
kubectl get daemonsets -A
kubectl get nodes -L feature.node.kubernetes.io/pci-10de.present,nvidia.com/gpu.product
```

先看系统是否采用此Operator与ClusterPolicy路径。没有这个资源或没有读取权限时，保留原因，不能据此断定节点没有驱动。再看设备插件的DaemonSet，把期望数量与就绪数量写成两列。下面只考虑平台计划覆盖A、H两机且没有第三台目标节点的情况。

|期望数量|就绪数量|优先查什么|
|---|---|---|
|1|1|谁没被选中，核对两台的发现标签、节点选择条件和部署范围|
|2|1|谁已经被选中却没准备好，沿该Pod的事件、初始化容器状态和驱动检查继续找|
|2|2|确认H机的插件与本机kubelet注册成功，再查资源名、健康清单、已分配量|

**自测。** A机插件就绪，H机插件尚未就绪。能否先让A机独占八张卡等着？先回到作业的成组启动要求。Operator能帮助H机补齐组件，但不会替作业保留另一台机器的八张卡。要把这两件事分别查证，才知道等待发生在哪里。
