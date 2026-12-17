# 容器进阶06　还没运行vLLM，谁把GPU交给了容器？

把同一个镜像放到八卡A100和八卡H200上，先把时间停在一个很窄的缝隙里。容器的初始进程已经有了进程号，稍后它才会执行`vllm serve /weights`。它将要看到的根目录里，为什么已经能找到这台机器的GPU设备文件？做镜像时，连最终用的是哪台机器都不知道。

沿[第01节的启动命令](01-docker-run与设备申请.md)走一遍。为了能逐个核对函数，本节用Linux上有主机管理权限的Docker守护进程，固定读Moby v27.5.1、runc v1.2.6和NVIDIA Container Toolkit v1.17.8。默认运行时为runc，NVIDIA钩子按传统的`legacy`模式工作，八张整卡均可供该练习使用。最后再看换成新版工具链后哪几步会变。两台机器实际用的版本和配置都要单独查。

## 谁读懂了all

命令里有两组容易看串的参数。`--gpus all`在镜像名前，交给Docker。`--tensor-parallel-size 8`在镜像名后，传给vLLM。把后一个8改成1，前面那份设备申请仍然没变。把前一个参数移到镜像名后面，Docker就不会把它作为设备申请来处理。

**图1　一个单词怎样变成运行配置里的两项改动**

```mermaid
flowchart TD
A["命令行的all"] -->|解析| B["请求全部GPU"]
B -->|按能力匹配| C["Docker的设备处理函数"]
C -->|写进进程环境| D["选择全部设备"]
C -->|登记执行时机| E["应用启动前的钩子"]
D -->|读选择条件| F["准备本次设备访问"]
E -->|由运行时调用| F
```

[Docker命令行](https://github.com/docker/cli/blob/v27.5.1/opts/gpus.go)将`all`编码为`Count = -1`，所需能力包含`gpu`。这解释了为什么请求里没有八个设备编号。假如把命令交给一台只有两张可用整卡的实验机，同一份申请也可能成功，后面的八路并行却凑不齐。

再读Moby的[设备匹配](https://github.com/moby/moby/blob/v27.5.1/daemon/devices.go)和[NVIDIA适配代码](https://github.com/moby/moby/blob/v27.5.1/daemon/nvidia_linux.go)。沿`init`、`handleDevice`、`setNvidiaGPUs`这三个函数看，注意它们执行的时间不同。

|发生在何时|代码根据什么决定|留下了什么|
|---|---|---|
|守护进程自身初始化|能否按它的搜索路径找到`nvidia-container-runtime-hook`|找到才注册这份NVIDIA设备处理逻辑|
|为本次启动准备运行配置|哪种处理逻辑能满足设备请求的能力集合|选中后执行修改配置的回调|
|处理全部设备的申请|请求数量为负，未指定单独的设备编号|给OCI进程环境追加`NVIDIA_VISIBLE_DEVICES=all`，再登记一个`prestart`钩子|

这里叫“设备驱动”的Docker代码运行在用户态，只会改运行配置。真正接受GPU控制请求的内核驱动已经在宿主机上。若Docker报无法为`gpu`能力选择设备驱动，先看当前守护进程、启动时能找到的辅助程序和请求内容。即使你现在登录的Shell能找到那个文件，也不能证明当时守护进程就找得到。

## 钩子怎样知道该改哪个容器

同一台主机可以同时创建两个容器。假设甲、乙都要读同一份驱动库，但只有甲应该看到某张卡。辅助程序若只知道卡名，就没法判断该把文件挂到哪里。还需要两个定位信息。**初始进程的主机PID能定位目标进程及其命名空间，运行配置所在的目录能找到这次启动的具体要求。**

**图2　runc在准备根目录的过程中留出一次同步机会**

```mermaid
flowchart TD
A["子进程准备好挂载"] -->|通知并等待| B["父进程收到同步消息"]
B -->|设置资源控制| C["取得创建中的容器状态"]
C -->|从标准输入传入| D["NVIDIA钩子"]
D -->|读配置并组织参数| E["设备配置程序"]
E -->|成功返回| F["父进程允许继续"]
F -->|子进程继续| G["切换根目录并等待启动"]
G -->|收到启动信号| H["执行vLLM"]
```

对照runc的[根目录准备](https://github.com/opencontainers/runc/blob/v1.2.6/libcontainer/rootfs_linux.go)和[父进程处理同步消息](https://github.com/opencontainers/runc/blob/v1.2.6/libcontainer/process_linux.go)。子进程在`syncParentHooks`处等。父进程收到`procHooks`，设置控制组资源，再以创建中的状态运行钩子。此刻尚未切换到新根，应用也没有开始执行。这里的名字`prestart`很容易让人误以为要等到`runc start`才做这件事。在这条路径上，它发生在[第03节](03-containerd与runc.md)讲的`runc create`期间。

顺着[NVIDIA钩子的配置读取函数](https://github.com/NVIDIA/nvidia-container-toolkit/blob/v1.17.8/cmd/nvidia-container-runtime-hook/container_config.go)走。它从标准输入读状态，用其中的`bundle`目录找到`config.json`，读出进程环境、挂载和根目录。接着看[钩子的执行入口](https://github.com/NVIDIA/nvidia-container-toolkit/blob/v1.17.8/cmd/nvidia-container-runtime-hook/main.go)。它把目标PID、根目录、设备选择和能力要求转换成参数，调用`nvidia-container-cli configure`。若镜像声明了驱动兼容条件，检查也可能在这个阶段失败。此时即使模型文件完好，vLLM也没有机会打开它。

## 一个设备文件为什么还不够

[配置程序](https://github.com/NVIDIA/libnvidia-container/blob/v1.17.8/src/cli/configure.c)先查询驱动和设备信息，按条件选出设备，再调用`driver_mount`和`device_mount`，最后可更新容器内的动态链接缓存。沿[挂载实现](https://github.com/NVIDIA/libnvidia-container/blob/v1.17.8/src/nvc_mount.c)看，选定的设备节点可以通过绑定挂载出现在容器的文件系统里，容器进程打开后仍然进入宿主机的驱动。

**图3　一次CUDA初始化要同时满足哪些条件**

```mermaid
flowchart TD
A["镜像里的PyTorch"] -->|调用CUDA接口| B["加载用户态驱动库"]
C["宿主机驱动组件"] -->|按能力提供| B
D["主机设备节点"] -->|绑定挂载| E["进程能找到设备路径"]
B -->|发起打开请求| F["检查设备访问权限"]
E -->|确定目标| F
F -->|获准访问| G["进入宿主机内核驱动"]
G -->|完成设备初始化| H["建立可用的执行环境"]
```

|从容器进程往下看|典型来源|它解决什么问题|
|---|---|---|
|vLLM、PyTorch、CUDA运行时库和NCCL|镜像及其应用依赖|怎样加载模型、发起计算和通信|
|`libcuda.so.1`、管理库NVML|通常由宿主机驱动组件提供，按需要引入|分别给计算程序和管理工具提供驱动接口|
|`/dev/nvidiactl`、每张卡的设备节点、按需提供的`/dev/nvidia-uvm`|宿主机的字符设备|让驱动库与内核驱动交互|
|进程凭据、设备访问规则和安全策略|进程身份与主机内核|决定打开、使用这些设备的操作能否通过|
|GPU及其显存|当前宿主机|执行工作进程提交的命令，存放权重和中间结果|

拿`/dev/nvidia0`举例。目录中看见它，只说明能查到这个名字。内核根据字符设备的主、次设备号识别目标，还要检查访问权限。沿[第05节的cgroup v2](05-Cgroups与资源账本.md)回看，设备访问可以受挂在控制组上的BPF程序约束。把普通空文件命名成同样的路径，也没有对应的设备功能。更往下的文件描述符、控制请求与命令队列见[内核进阶06](../../08-Linux与服务器操作系统/内核与推理请求/06-GPU驱动与异步提交.md)。

再做一次反推。容器中`nvidia-smi`能列出八张卡，程序加载`libcuda.so.1`却失败。先查[NVIDIA驱动能力](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)。`utility`用于NVML和管理工具，`compute`用于CUDA计算。若只引入了管理组件，上面两条记录可以同时成立。即使两种能力齐全，也要核实进程实际加载的库、版本以及初始化错误。

## 机器升级过，为什么找不到这段钩子

新版环境还可能用容器设备接口（CDI）。把一张卡需要加入的设备节点、挂载、环境变量或辅助动作列成一条有名字的记录。知道这个名字的组件读取记录，就能把改动并入运行配置。这里值得追问的是谁生成记录，谁把它应用到容器上。

**图4　根据实际入口决定查哪份记录**

```mermaid
flowchart TD
A["先核对设备请求和运行时"] -->|本课传统路径| B["Docker登记钩子"]
A -->|引擎原生CDI| C["引擎解析设备名称"]
A -->|NVIDIA即时生成| D["运行时按需生成描述"]
B -->|创建期间| E["钩子直接配置设备"]
C -->|查现有描述| F["修改OCI配置"]
D -->|应用内存中的描述| F
E -->|检查结果| G["核对进程可用的设备"]
F -->|运行时落实配置| G
```

|入口|需要核对的证据|容易误判的地方|
|---|---|---|
|本课`--gpus all`和默认runc|守护进程注册与钩子执行记录|在运行时字段中看到runc，仍可能已调用NVIDIA钩子|
|Docker原生CDI，例如`--device nvidia.com/gpu=all`|引擎的CDI支持、设备描述和可解析名称|引擎支持CDI并不说明本次用了这个入口|
|由`nvidia-container-runtime`处理的即时CDI模式|选中的运行时、模式、请求和实际运行配置|只查磁盘上的静态文件，可能漏掉即时生成的内容|

[Docker守护进程文档](https://docs.docker.com/reference/cli/dockerd/)说明Linux容器从Engine 28.3.0起默认启用CDI支持。[NVIDIA Container Toolkit 1.18.0的变化](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/release-notes.html)涉及另一项默认值，NVIDIA容器运行时转向即时生成CDI描述。传统模式保留但已弃用。这两条版本信息各管一个组件。即使使用CDI，也可能有辅助钩子。不要把两套设备注入办法叠加到同一请求里。

## 两台服务器各填一张检查单

在获准的Docker实验环境里，下面的查询只读现有配置。最后一行只在装有相应工具的主机上使用。设备名称可能含硬件标识，笔记只保留数量和差异。

```bash
docker version --format '{{.Server.Version}}'
docker inspect --type container --format '{{.HostConfig.Runtime}} {{json .HostConfig.DeviceRequests}}' lesson-vllm
nvidia-ctk cdi list
```

第一行看当前连接的守护进程版本。第二行看Docker保存的运行时和设备请求。第三行查[本机可解析的CDI条目](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)。其中哪一行证明vLLM已经算过一次？

三行都不能。设A机从一开始就报设备能力匹配失败，先核对图1。H机已经算过一段时间，却在控制组更新后突然无法查询GPU。此时先找访问丢失的时间，核对当时的运行时模式、设备访问规则和驱动错误。[NVIDIA记录的一个已知情形](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/troubleshooting.html)是传统钩子在运行时配置以外补上的设备权限，可能在后续更新中丢失。仅凭一条管理库错误还无法认定原因。

接下来假定两台机器都已把设备和驱动组件交给容器。读[第07节](07-vLLM八卡执行.md)，看同一个容器怎样让八个工作进程各自选卡，第一次计算又发生在哪里。
