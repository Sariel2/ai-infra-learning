# 容器进阶01　已经打印了容器ID，为什么八张卡都没动？

同事在八卡A100服务器上启动vLLM，终端先出现一长串字符，紧接着又报告找不到满足GPU要求的设备驱动。另一个人在八卡H200上执行相同命令，终端正常返回，马上访问服务却连不上。这两个人都说“容器已经起来了”。你会先让他们各看哪条记录？

先明确一件事。**Docker可以先为容器分配身份、记录配置，过一会儿才尝试运行它的第一个进程。** 而进程开始运行后，还得有时间初始化八张卡、装载权重、准备缓存和处理请求。我们沿一条命令走，遇见一个能独立失败的步骤就停下来，看看手里已经有什么。

## 一行命令里有两套参数

假设在两台Linux服务器上分别操作本机Docker Engine。每台机器有八张完整GPU，均未切分，两机互不借卡。已经准备好与主机架构适配、经过审核的本地镜像和完整模型目录。模型支持所选精度和八路张量并行。示例用Ubuntu Server 24.04 LTS、常规特权守护进程和非特权容器。实际机器上的版本、容量与占用都还需要另查。

下面是供拆解的命令。运行会创建容器、占用计算资源并发布服务端口。学习只需读它和后面的记录。`--pull=never`只约束Docker拉取镜像，并不禁止应用访问网络。这里的路径、资源上限和端口均为练习值。

```bash
docker run --gpus all --pull=never --name lesson-vllm -d \
  --cpus 4 --memory 32g --shm-size 8g \
  --mount type=bind,src=/srv/lesson/model,dst=/weights,readonly \
  -p 127.0.0.1:18000:8000 \
  --entrypoint vllm \
  vllm/vllm-openai:v0.10.2 \
  serve /weights --served-model-name lesson \
  --tensor-parallel-size 8 --max-model-len 4096
```

在纸上圈出`vllm/vllm-openai:v0.10.2`。它左边是Docker怎么准备环境，右边是要交给入口程序的参数。命令行里的反斜杠和换行先由Shell处理。Docker收到一串分开的参数，碰到镜像名后停止把后面的选项当作自己的开关。可以在[Docker CLI的run实现](https://github.com/docker/cli/blob/v27.5.1/cli/command/container/run.go)里找`SetInterspersed(false)`。

**图1　两套参数最后在同一个进程相遇**

```mermaid
flowchart TD
A["Shell拆成参数列表"] -->|镜像名以前| B["Docker运行选项"]
A -->|镜像名| C["选择镜像及其默认值"]
A -->|镜像名以后| D["程序参数"]
B -->|设备和挂载等配置| E["宿主机准备运行环境"]
B -->|显式入口| F["选择可执行程序vllm"]
C -->|提供程序和依赖| F
F -->|程序名| G["组装进程参数"]
D -->|从serve开始追加| G
E -->|环境已准备| H["运行入口程序"]
G -->|执行指定命令| H
```

|选项|谁理解它|本例的具体效果|
|---|---|---|
|`--gpus all`|Docker设备申请逻辑|向当前守护进程申请全部匹配的GPU，未指定进程数量|
|`--name lesson-vllm -d`|Docker|指定容器名，让客户端在后台运行模式下返回，无需等待应用退出|
|`--cpus 4 --memory 32g`|守护进程、运行时和Linux内核|限制组内CPU时间和主机内存，不约定四个固定CPU核，也不设置显存容量|
|`--shm-size 8g`|容器运行环境|设置私有共享内存挂载的容量上限，这8GiB没有预先分配给进程|
|`--mount ... readonly`|守护进程和运行时|让容器从`/weights`读取宿主机示例目录，普通文件经此挂载只读|
|`-p 127.0.0.1:18000:8000`|Docker网络配置|把本机回环地址的18000端口映射到容器的8000，应用自己负责监听|
|`--entrypoint vllm`|Docker合并镜像配置|覆盖默认入口，让后面的参数交给镜像中的vllm命令|
|`serve /weights --served-model-name lesson`|vLLM|读容器内路径，以lesson作为对外模型名|
|`--tensor-parallel-size 8 --max-model-len 4096`|vLLM|张量并行度为8，模型序列长度上限设为4096，提示与输出共同占用上下文|

为什么特意写入口？看[v0.10.2镜像的最终构建阶段](https://github.com/vllm-project/vllm/blob/v0.10.2/docker/Dockerfile)，默认入口用Python模块启动API服务。这里显式换成镜像中的`vllm`，最终程序接收`serve /weights ...`。[vLLM的serve子命令](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/entrypoints/cli/serve.py)把模型位置转给服务逻辑。保留默认入口时得按原入口接受的参数重写命令，不能机械地去掉`--entrypoint`。

本卷用Docker CLI和Moby v27.5.1固定代码位置，只用于读源码。生产环境应核对受支持的版本与访问控制。[Docker端口发布文档](https://docs.docker.com/engine/network/port-publishing/)特别提醒，在28.0.0以前的版本里，即使绑定到回环地址，同一二层网络里的其他主机仍可能访问到发布端口。练习所给的地址不能独自承担访问控制。

## 选错守护进程，查哪张卡都没用

想象你在笔记本上敲命令，当前Docker上下文却指向A机。客户端解析字符串，守护进程才负责找镜像、检查宿主目录、创建网络和安排设备。因此`/srv/lesson/model`得存在于A机上。本地能用文件管理器看到权重，对于这次启动没有证明力。若切到H机，同名的本地镜像和目录也可能完全不同。

这里把客户端和守护进程约定在同一台Linux机器上。客户端通常通过Unix域套接字发送HTTP形式的Engine API请求，内核把字节交给另一个本地进程。这个入口有很高的主机管理权限。运行模型本身无需把Docker管理套接字挂进推理容器。可对照[上下文选择](https://docs.docker.com/engine/manage-resources/contexts/)、[绑定挂载的来源](https://docs.docker.com/engine/storage/bind-mounts/)和[守护进程权限边界](https://docs.docker.com/engine/security/)。

## all怎样变成一份设备申请

先把八张卡的型号盖住，只看三个字段。Docker CLI用[GPU参数解析器](https://github.com/docker/cli/blob/v27.5.1/opts/gpus.go)读`all`，再由[容器选项组装代码](https://github.com/docker/cli/blob/v27.5.1/cli/command/container/opts.go)把结果放进主机配置。以下是`HostConfig.DeviceRequests`中与本题有关的字段投影，省略了空设备列表与其他选项。

```json
[
  {
    "Driver": "",
    "Count": -1,
    "Capabilities": [["gpu"]]
  }
]
```

减一在这里是双方约定的“全部”。若把相同命令用到只有两张可供该路径使用的整卡机器，客户端仍会写减一。它没有先去数八张卡。空驱动名表示没有指定处理这份申请的实现。外层能力列表给出可接受的组合，内层组合中的条件需要一起满足。本例只要求一组里的`gpu`能力。

**图2　从申请到可见设备，中间还有几次判断**

```mermaid
flowchart TD
A["客户端读到all"] -->|数量记为负一| B["保存设备申请"]
B -->|启动时组装运行规范| C["按能力寻找实现"]
C -->|未找到| D["启动报设备匹配错误"]
C -->|匹配本例的实现| E["填入可见范围和钩子"]
E -->|运行时调用工具链| F["准备设备和驱动组件"]
F -->|进程启动后| G["CUDA枚举可用设备"]
```

守护进程里的[设备匹配逻辑](https://github.com/moby/moby/blob/v27.5.1/daemon/devices.go)会找能处理这组能力的实现。本例在启动守护进程时已经能找到NVIDIA运行时钩子，采用[该版本的NVIDIA设备处理逻辑](https://github.com/moby/moby/blob/v27.5.1/daemon/nvidia_linux.go)。它会把负数翻译成全部可见设备的环境设置，并登记后续钩子。驱动名留空和系统没装NVIDIA内核驱动，是两件可以分别查证的事。

|查到的东西|能给出的结论|还不清楚什么|
|---|---|---|
|保存的`Count`等于−1|这次申请全部匹配设备|最终有几张进入容器|
|容器中的管理工具能列出8张|管理查询通路能看到八张卡|计算库能否初始化、是否有空闲显存|
|工作进程完成八份设备映射|知道每份任务打算用哪张卡|通信是否正常，是否真的有请求在运行|
|带模型名的合成请求成功生成|本次服务请求得到有效回答|仅凭回答无法确认每一份计算由哪张卡完成|

## 两次API调用之间就有了容器ID

把`docker run`分成两封交给守护进程的消息。第一封带着镜像引用、入口、程序参数、资源和挂载要求。这里的镜像必须已存在于守护进程可用的本地镜像存储中。守护进程合并配置、准备容器可写层、登记容器后，回给客户端一个ID。第二封只要能指明要启动的容器，就能找到刚存下的配置。

**图3　ID输出与启动请求可以并行，应用就绪还在后面**

```mermaid
flowchart TD
A["客户端发送创建请求"] -->|验证并登记| B["守护进程返回容器ID"]
B -->|后台模式可并行输出| C["终端显示ID"]
B -->|按同一ID启动| D["守护进程准备挂载和网络"]
D -->|生成运行规范| E["创建运行时任务"]
E -->|启动初始进程| F["入口程序开始运行"]
F -->|模型初始化| G["服务具备推理能力"]
```

[创建请求](https://github.com/moby/moby/blob/v27.5.1/client/container_create.go)对应`POST /containers/create`。[启动请求](https://github.com/moby/moby/blob/v27.5.1/client/container_start.go)对应`POST /containers/{id}/start`，这里省略协商的API版本前缀。沿守护进程的[创建](https://github.com/moby/moby/blob/v27.5.1/daemon/create.go)和[启动](https://github.com/moby/moby/blob/v27.5.1/daemon/start.go)对读，可以找到准备可写层和调用`NewTask`的不同位置。后面还会遇到运行时自己的create和start，留意当时创建的究竟是哪一种对象。

再看图3的岔口。在这版客户端的后台路径上，打印ID的工作可以和后续启动请求并行，因此你可能先收到ID，再看到启动错误。即使整个命令成功返回，Docker也没有替你发送一次模型请求。

## 现在回到两台服务器

在获准的练习环境里，只对已有的同名容器查询下面几个字段。没有已创建的容器时可以直接用表中记录作答。只读[inspect格式化输出](https://docs.docker.com/reference/cli/docker/inspect/)能避免把完整环境变量和挂载明细带进笔记。

```bash
docker container inspect --format '{{.State.Status}} {{.State.Running}} {{.State.OOMKilled}}' lesson-vllm
docker container inspect --format '{{range .HostConfig.DeviceRequests}}{{.Count}} {{json .Capabilities}}{{end}}' lesson-vllm
docker container inspect --format '{{.Path}} {{index .Args 0}}' lesson-vllm
```

|合成记录|此刻优先检查|理由|
|---|---|---|
|A机已有ID，状态为created，启动错误指向GPU能力匹配|守护进程实际选到哪个设备实现，能否找到所需钩子|保存申请已经成功，仍未确认入口进程能运行|
|H机状态为running，入口是`vllm serve`，模型仍在加载|各分片加载进度、剩余资源与监听时刻|进程活着只能说明它尚未退出|
|把`--gpus all`挪到镜像名后，其他参数不变|先看设备申请是否消失，再看应用如何解析参数|这两个词被交给入口程序，Docker没把它们识别成自己的设备申请|

**练习**　同一台八卡服务器先后启动两个容器，两个都申请all，第二个一定因为第一份申请占用了八张卡而失败吗？

**答案**　这条路径不负责给第一份申请发放独占使用权。两份进程可能看到同样的八张卡，直到分配显存或共同使用计算资源时才发生冲突。应核对任务分配规则、实际设备映射和现有负载。不能靠重复启动来试探空闲量。

下一步去看[镜像与OverlayFS](02-镜像与OverlayFS.md)。沿`/weights`反查，解释为什么镜像里明明有文件，容器里却只看到一个空目录。
