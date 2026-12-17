# 容器进阶03　已经有了进程号，为什么vLLM还没执行？

把一次启动停在一个很短的瞬间。系统里已经有个进程，它在容器里面的编号是1。根目录和`/weights`都准备好了，检查显卡的启动钩子也已成功返回。但这个进程还没执行`vllm serve`，一行模型加载日志也没有。这算启动失败吗？

先问一句，谁报告的“创建成功”？Docker、containerd和runc都用到创建这个词，创建出来的东西却不一样。下面在[上一节的合并根目录](02-镜像与OverlayFS.md)上继续，固定读Moby v27.5.1、containerd v1.7.25和runc v1.2.6的Linux实现。各个版本只用来对照代码。两台八卡服务器的实际安装版本需分别查。

## 把命令里的一个run拆成两对创建和启动

先看外面一对。命令行客户端请求Docker守护进程`dockerd`创建一个叫`lesson-vllm`的容器。假设只做到这里，就可以查到这份容器的设置和镜像信息。你甚至可以先建好它，过一段时间再启动。期间不必留一个Python进程空等。

等到Docker收到启动请求，才沿本例路径准备网络、挂载和进程配置，交给下一层运行。此时才有里面一对。底层运行时runc先创建初始进程，准备好它所处的执行环境。等到收到启动操作，才允许该进程执行指定程序。

**图1　内层的两次操作都在Docker启动阶段发生**

```mermaid
flowchart TD
A["Docker创建请求"] -->|保存配置与可写层| B["Docker容器记录"]
B -->|Docker启动请求| C["准备运行配置"]
C -->|交给containerd| D["登记容器元数据"]
D -->|创建任务| E["shim调用runc create"]
E -->|环境已就绪| F["初始进程等待"]
F -->|启动任务| G["shim调用runc start"]
G -->|允许执行| H["进程运行vLLM入口"]
```

读[Moby的containerStart](https://github.com/moby/moby/blob/v27.5.1/daemon/start.go)，从`createSpec`向下找三个动作。`ReplaceContainer`按这次运行配置建立或替换containerd中的容器记录。`ctr.NewTask`请求创建运行任务。`tsk.Start`才启动这份任务。调用之间还要检查错误并做必要的初始化。折叠成一个“启动耗时”，就很难看出时间花在了哪一层。

|你拿到的证据|此时能确认什么|仍不能确认什么|
|---|---|---|
|Docker创建接口返回ID|Docker已经有这次创建的记录|NVIDIA钩子是否执行|
|containerd登记了容器|有了容器配置与运行时信息|这一次任务的初始进程是否创建成功|
|本例的`NewTask`成功返回|底层的创建操作已完成，能取得初始进程号|vLLM是否已经读取配置文件|
|任务启动成功|启动操作已走通|八张卡是否都完成了模型初始化|

还要区别两个时间点。上表第一行讲的是创建接口。终端使用`docker run -d`时，客户端还会请求启动。只凭最后抄下来的一串ID，很难还原每个阶段分别何时成功。

## 谁把根目录和命令交给runc

从进程的角度看，它得知道从哪里找程序，以什么身份执行，还能打开哪些设备。Docker根据镜像、这次命令和实际宿主机条件生成一份具体描述。开放容器倡议的[运行时包规范](https://github.com/opencontainers/runtime-spec/blob/v1.2.0/bundle.md)把这套交接材料称作bundle。其中`config.json`描述怎么启动，`root.path`指向进程将要使用的根文件系统。

**图2　容器记录和运行任务各自拿到了什么**

```mermaid
flowchart TD
A["命令与镜像默认设置"] -->|合成| B["OCI运行配置"]
C["合并根目录"] -->|记录路径| B
D["设备与挂载要求"] -->|写入| B
B -->|登记| E["containerd容器记录"]
E -->|创建任务时准备| F["运行时包"]
G["标准输出和错误通道"] -->|随创建任务交接| H["运行时shim"]
F -->|给出目录位置| H
H -->|调用| I["runc准备初始进程"]
```

沿[容器配置生成代码](https://github.com/moby/moby/blob/v27.5.1/daemon/oci_linux.go)，可以看到经典存储路径里`root.path`取自容器已经准备好的`BaseFS`。在[containerd的NewBundle](https://github.com/containerd/containerd/blob/v1.7.25/runtime/v2/bundle.go)里找写入配置的地方。即便看到运行时包目录下还有一个叫`rootfs`的目录，最终也要按[配置里的根路径](https://github.com/opencontainers/runtime-spec/blob/v1.2.0/config.md)确认从哪里取文件。

|从本例反推的字段|放进了什么|哪个问题应在这里查|
|---|---|---|
|`process.args`|`vllm`、`serve`、`/weights`以及后续参数，逐项传入|参数到底交给Docker还是交给vLLM|
|`root.path`与`mounts`|容器根目录和额外挂载项，包括只读模型目录|能否找到程序和模型文件|
|`linux.namespaces`|各类隔离环境的创建或加入方式|进程看见哪套进程号和网络|
|`linux.resources`|CPU、主机内存等约束|为什么主机有空闲资源，进程仍可能等|
|`hooks.prestart`|本例由Moby安排的NVIDIA启动钩子|应用日志出现前，设备准备为何会报错|

containerd接下来需要一个进程负责这份运行任务。[Runtime v2](https://github.com/containerd/containerd/blob/v1.7.25/runtime/v2/README.md)把这层程序称为shim。本例使用`containerd-shim-runc-v2`。在[任务管理代码](https://github.com/containerd/containerd/blob/v1.7.25/runtime/v2/manager.go)中，先找到`TaskManager.Create`取得shim，再看它发出创建任务请求。shim一侧的[Init.Create和Init.Start](https://github.com/containerd/containerd/blob/v1.7.25/pkg/process/init.go)把操作交给runc。

runc擅长按配置准备并启动进程。它的创建和启动命令完成后都可以退出。服务接下来运行十小时，仍得有人跟踪进程生死、处理输入输出的交接。shim会留下来。这里画的是调用关系，不能把整条线照抄成服务运行十小时后的父子进程树。

## 初始进程在等两次不同的通知

第一次发生在`runc create`里。初始进程已经有了自己的挂载环境，正在准备根目录。准备设备时，某些操作需要由仍在运行时一侧的程序完成。两边怎样保证程序不会提前往下跑？

**图3　旧式NVIDIA钩子在创建期间插入的位置**

```mermaid
flowchart TD
A["初始进程准备根目录"] -->|按配置处理挂载| B["请求父进程配合"]
B -->|发出同步消息| C["运行时一侧设置资源"]
C -->|按配置执行| D["NVIDIA启动钩子"]
D -->|失败| E["创建失败并清理"]
D -->|成功且其余步骤通过| F["回复准备完成"]
F -->|初始进程继续| G["切换进程根目录"]
G -->|完成后续初始化| H["等待启动操作"]
```

对照runc的两处源码。初始进程在[prepareRootfs](https://github.com/opencontainers/runc/blob/v1.2.6/libcontainer/rootfs_linux.go)中处理挂载，执行`syncParentHooks`。父进程在[procHooks分支](https://github.com/opencontainers/runc/blob/v1.2.6/libcontainer/process_linux.go)设置控制组资源，执行配置中列出的钩子，成功后答复。按本例独立挂载命名空间的常规路径，初始进程随后才通过`pivot_root`切到准备好的根目录。

这解释了一个常见困惑。名字叫`prestart`，它却可能让`runc create`直接失败。[Moby的设备处理代码](https://github.com/moby/moby/blob/v27.5.1/daemon/nvidia_linux.go)在本例里登记这种旧式钩子，[OCI生命周期](https://github.com/opencontainers/runtime-spec/blob/v1.2.0/runtime.md)把它放在创建过程中。其他设备注入方式要另查，详见[第06节](06-NVIDIA容器工具链.md)。

第二次等待发生在准备执行应用时。Linux有一种叫[FIFO的命名管道](https://man7.org/linux/man-pages/man7/fifo.7.html)。一端以阻塞方式只写打开它，如果还没有读端，打开操作本身就会等待。runc利用了这个特性。

**图4　创建命令已经退出，谁让等着的进程继续跑**

```mermaid
flowchart TD
A["初始进程准备执行程序"] -->|以写端打开| B["等待管道另一端"]
C["shim收到启动任务请求"] -->|调用runc start| D["打开管道读端"]
B -->|两端接通| E["初始进程可以继续"]
D -->|两端接通| E
E -->|完成同步和启动钩子| F["执行指定程序"]
F -->|同一进程号| G["vLLM开始初始化"]
```

初始进程在[standard_init_linux.go](https://github.com/opencontainers/runc/blob/v1.2.6/libcontainer/standard_init_linux.go)里到达写端。另一边，[runc start](https://github.com/opencontainers/runc/blob/v1.2.6/start.go)调用[Container.Exec](https://github.com/opencontainers/runc/blob/v1.2.6/libcontainer/container_linux.go)打开读端。双方接通后，初始进程写入同步字节，执行剩余启动步骤。这里的私有管道只用来协调启动，别把它和承接服务日志的标准输出管道混在一起。

[execve](https://man7.org/linux/man-pages/man2/execve.2.html)成功执行时，原进程换上新程序，进程号保留。本例假设没有另加`--init`或外层启动脚本。若`vllm`入口是带解释器声明的脚本，接下来就能在这个进程里运行Python代码。以后创建推理工作进程是另一件事。八卡张量并行也不会让Docker在这里创建八个容器。

## 退出时还能留下哪些证据

在有权查看教学容器的主机上，下面两行只读当前状态和近期事件。没有对应环境就用表格练习。

```bash
docker container inspect --format '{{.State.Status}} {{.State.Pid}} {{.State.ExitCode}}' lesson-vllm
docker events --since 10m --until 0s --filter type=container --filter container=lesson-vllm --format '{{.TimeNano}} {{.Action}}'
```

[事件历史](https://docs.docker.com/reference/cli/docker/system/events/)有保留上限。同名容器还可能已经换过实例，先在现场核对属于同一次创建。命令输出里的进程号按引擎主机理解，进程还在运行时，退出码字段不能当作成功结论。

|合成记录|可以推到哪一步|接下来核对|
|---|---|---|
|另一次试验中，A机有创建事件，启动错误指向NVIDIA钩子执行失败|底层创建到过设备准备阶段|检查工具链和驱动，此时可以没有vLLM日志|
|H机记录到启动，随后退出，应用日志报缺少第三片|程序已执行并尝试读取权重|复查源目录、索引和文件|
|另一轮状态是运行中，只有一个主进程号|本次查询时主进程尚在|查各工作进程的初始化和一次有效生成|

第二行中，主进程退出后，shim处理退出通知，经containerd上报[任务退出事件](https://github.com/containerd/containerd/blob/v1.7.25/runtime/v2/runc/task/service.go)。[Docker的退出处理](https://github.com/moby/moby/blob/v27.5.1/daemon/monitor.go)收集退出状态、清理任务，按策略决定是否重启。本例没有自动重启或自动移除，退出后还可以查容器记录。旧进程的显存内容无法靠重新启动容器恢复。

**追问**　A机和H机的进程表里都找不到`runc`，能据此判断两边在同一步失败吗？不能。短暂的调用可能早已结束。A机要定位创建时的错误，H机的应用日志已把问题缩小到启动后的文件读取。接着去[第04节](04-Namespace与进程隔离.md)，弄清同一个初始进程为什么在两边看起来有不同的编号。
