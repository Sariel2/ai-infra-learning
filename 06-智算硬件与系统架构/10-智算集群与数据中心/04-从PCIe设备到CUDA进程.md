# 从PCIe设备到CUDA进程

同一个训练镜像，放到A机能算出结果，放到H机却在第一个自定义算子报错。两边的`nvidia-smi`都列出了八张卡。A机是A100，H机是H200。既然连型号和温度都读得出来，为什么训练还会失败？

先把错误发生的时刻圈出来。一个普通进程读取温度、一个CUDA进程申请显存、一个算子真正执行机器指令，分别要走哪些软件？沿着这三次动作往下看，就能知道下一份证据该去哪里找。

## 系统先把设备交给谁

Linux通过PCIe发现GPU，能读出设备的厂商和型号。到这里，它知道这条总线上有一块设备。接下来要有认识这块设备的驱动接手，建立访问硬件的办法，管理不同进程申请的资源。给进程分配哪个显存地址范围、哪些设备能被它打开，都不能只凭一个PCI地址决定。

在有查看权限的Linux节点上，可以先对照三份记录。以下命令用来读取当前状态，两台机器分别记录。原始设备地址和标识留在现场。

```bash
lspci -Dnnk -d 10de:
lsmod | grep '^nvidia'
cat /proc/driver/nvidia/version
```

第一条按英伟达的厂商编号筛选。先找GPU控制器，再看对应设备的`Kernel driver in use`。同一厂商还可能有交换芯片等设备，不能把所有行都数成GPU。`Kernel modules`一项列出可能支持设备的模块，实际绑定看前一项。

第二条列出当前加载的模块。以常见Linux驱动为例，`nvidia.ko`负责底层设备访问，`nvidia-uvm.ko`参与统一内存管理，支持CPU和GPU共享访问内存等功能。`lsmod`里后者通常写成`nvidia_uvm`。有的模块按需加载。看见一个模块，无法证明八个设备都由它成功接管。第三条帮助确认当前运行的驱动版本。装在磁盘上的软件包可能比已加载的版本新。

模块的分工可对照[英伟达Linux驱动组件说明](https://download.nvidia.com/XFree86/Linux-x86_64/510.47.03/README/installedcomponents.html)。这份说明对应较早的Linux驱动，用来辨认组件。当前开放式和专有内核模块的适用范围以[驱动安装指南](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/latest/kernel-modules.html)为准。

**先做一道判断。** A机的八个GPU控制器都在PCIe树上，只有七个绑定了预期的驱动。新建两个训练容器能补回第八张卡吗？容器运行在这个节点的内核上，重建容器并没有解释第八张卡为何没绑定。先定位这一张卡在启动时的驱动记录，并确认它是否另有用途，例如由虚拟化平台接管。

## 读温度和跑一个加法，入口不同

![CUDA工具包与用户态和内核态驱动的分界](https://docs.nvidia.com/deploy/cuda-compatibility/latest/_images/CUDA-components.png)

英伟达CUDA兼容性指南图1 · CUDA工具包与用户态和内核态驱动的分界　[看原图](https://docs.nvidia.com/deploy/cuda-compatibility/latest/_images/CUDA-components.png) · [出处](https://docs.nvidia.com/deploy/cuda-compatibility/latest/why-cuda-compatibility.html)

看图里最下面的灰框。上面一层是`libcuda.so`，运行在使用GPU的进程里。下面一层是刚才见过的`nvidia.ko`，运行在主机内核里。灰框上方还有一块蓝色的CUDA Toolkit。图中的双向箭头跨过了程序和驱动之间的接口。

先沿查询温度这条路走。`nvidia-smi`的许多功能通过英伟达管理库NVML访问驱动。管理库可以读出设备名称、温度和运行状态。这个查询无需拿出训练镜像里的矩阵乘内核，也没有检验那个内核能不能在H200上执行。

再沿一次向量加法往下走。程序若使用CUDA Runtime，常见入口是`libcudart`提供的函数，运行时也可以静态链接进程序。它借助用户态CUDA驱动管理执行所需的上下文、设备内存和流。上下文保存这次执行所依赖的资源与状态。提交工作后，GPU再按流的依赖取出任务，执行相应的设备指令。程序也可以直接调用Driver API。主机内核驱动参与资源管理，不需要为向量中的每一个元素分别进入操作系统。

这两条路共用一部分底层设施。管理库能返回八个温度，说明其中一部分已经能工作。要判断训练进程走到了哪一步，继续检查它到底能打开哪些设备、装入了哪些库。

## 为什么同一台机器，容器里只看到两张卡

![容器启动前的运行时钩子与设备驱动](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/_images/runtime-architecture.png)

英伟达容器工具包架构原图 · 容器启动前的运行时钩子与设备驱动　[看原图](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/_images/runtime-architecture.png) · [出处](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/arch-overview.html)

从上面的containerd往下看。这幅图展示使用运行时钩子的一种实现。运行时在启动容器进程前，让工具依据分配结果准备设备和相关驱动组件。看右下角的NVIDIA driver，括号里把CUDA和NVML分开写了。左下角的容器进程需要通过已准备好的这些接口使用节点设备。另一类实现可通过[容器设备接口CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)描述所需设备及环境，不一定出现图中同名的钩子。

想象一个Pod只获配两张卡。先后有三次范围变化。

1. 节点有八张卡。设备管理组件决定把哪两张交给容器。现场用本机记录的GPU唯一标识对应物理设备，不能只记当时列表里的第几行。
2. 容器运行时让这两张卡的设备文件与必要组件出现在容器里，并受访问权限限制。在使用英伟达传统运行时配置的环境中，`NVIDIA_VISIBLE_DEVICES`会影响暴露范围，`NVIDIA_DRIVER_CAPABILITIES`影响驱动功能。按[容器工具包说明](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)，`utility`涉及NVML和管理工具，`compute`涉及CUDA计算。缺少管理工具也可能仅仅是镜像里找不到命令。
3. 训练进程还能用`CUDA_VISIBLE_DEVICES`缩小或重排自己可见的集合。假设此时两张设备在进程筛选前分别是0和1。变量取`1,0`时，程序的`cuda:0`对应原来的1。取`1`时，这个进程只有一张卡，仍然从`cuda:0`开始编号。[CUDA枚举规则](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)给出了具体例子。这个变量无法授予容器原本没有的设备权限。

回到两机各一个训练Pod、各申请八张独占整卡的题设。若同一Pod内八个进程都能看到同序的八张卡，可以按本地进程号分别选0到7。若启动器已经把每个子进程限制为各自一张卡，八个进程都用逻辑0也可能正确。判断是否撞卡，要把每个进程实际打开的设备还原到同一台主机的物理标识。只数日志里的0会误判。

## 读懂三处版本，再看算子包里有什么

|观察位置|它回答的问题|仍需补的证据|
|---|---|---|
|`nvidia-smi`里的CUDA Version或CUDA UMD Version|当前驱动宣告能支持到什么CUDA版本|训练程序实际带了哪个运行时|
|`nvcc --version`|这个环境找到的是哪一份CUDA编译器|预编译的程序是否由它构建。运行镜像也可能没有编译器|
|框架构建记录和扩展编译记录|这两个软件分别针对什么环境构建|运行时实际装入的库和设备代码是否匹配|

看到两个版本号不同，先查[兼容范围](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)。新驱动通常可以运行基于较早工具包构建的程序。同一主版本内使用较新工具包和较早驱动时还要满足最低驱动要求，新功能或需要即时编译的代码仍可能受限制。版本栏的定义可查[管理工具手册](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。

![同一个可执行文件中的CPU代码与多份GPU代码](https://docs.nvidia.com/cuda/cuda-programming-guide/_images/fatbin.png)

英伟达CUDA编程指南图10 · 同一个可执行文件中的CPU代码与多份GPU代码　[看原图](https://docs.nvidia.com/cuda/cuda-programming-guide/_images/fatbin.png) · [出处](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)

现在可以回到开头的故障。看下方fatbin框里的四行。三行CUBIN是已经面向具体架构生成的二进制代码。PTX是可由驱动进一步编译的中间指令，同样有目标架构要求。图中的红色拼写标记来自原图。

按[英伟达计算能力表](https://developer.nvidia.com/cuda-gpus)，A100是8.0，H200是9.0。假设出问题的扩展只装了图中这四份代码。A机可选`SM_80 CUBIN`。H机没有对应的`SM_90`，不能直接拿另一个主架构的机器码来执行。图上唯一的`COMPUTE_120 PTX`面向更新的硬件，H200也不能靠它补齐这一份代码。把PTX换成适用两者的普通低目标版本，还要确认驱动能编译这种PTX版本、算子没有其他功能限制。编译与执行的关系可回看[从CUDA源码到机器指令](../02-GPU微架构/02-从CUDA源码到机器指令.md)。

## 练习，三份扩展包在两台机器上各跑一次

把同一个自定义向量加法内核打成三份扩展。固定输入`[1, 2]`和`[3, 4]`，输出应为`[4, 6]`。每次换包都在新进程里验证，先同步检查框架自带的加法，再单独调用扩展并等待结果。假设两台机器的框架加法都通过，扩展的主机依赖也齐全，只有下表这一个设备内核需要选择代码。

| 扩展包 | 已编译的机器码 | 可供即时编译的PTX |
|---|---|---|
| 甲 | 只有`sm_80` | 没有 |
| 乙 | 只有`sm_90` | `compute_80`，两端驱动都能解析 |
| 丙 | 只有`sm_80` | `compute_80`，生成工具较新，超出H机驱动能解析的PTX版本 |

题设沿用[英伟达Hopper兼容性指南](https://docs.nvidia.com/cuda/hopper-compatibility-guide/index.html)中的常规选择顺序，不强制即时编译，也不使用架构特有的指令变体。先在纸上画六个空格，每格填“直接执行”“即时编译后执行”或“失败”。失败时还要写出检查停在哪一步。

**先查有没有能直接执行的版本。** A100可以直接用甲、丙的`sm_80`。H200可以直接用乙的`sm_90`。这三格都应得到`[4, 6]`。即便丙里还留着一份较新的PTX，A机这一次也不必用到它。

**剩下三格再检查PTX。** A100跑乙时，先排除`sm_90`，驱动还能把适用的PTX编成自己的机器码，得到第四个正确输出。H200跑甲时找不到可用版本。H200跑丙时能找到目标合适的PTX，却在解析它时失败。两次都没有执行到加法，补救方向不同。甲需要补适用的设备代码，丙先核对生成PTX的工具与实际负责即时编译的驱动。

把`compute_80`理解为这份程序要求的硬件起点。把PTX版本理解为写这份程序用的语言版本。硬件满足前者，驱动仍可能读不懂后者。现场加载可能提前发生，也可能推迟到第一次调用。留下最先失败的API和错误原文，不能仅凭日志打印的先后给两个包判同一个原因。

**自测。** 两机的基础张量加法都已通过，只有H机第一次调用某个扩展时报设备内核不适用，先查什么？先保留该次错误，核对扩展实际加载的文件、编译目标和可用PTX。框架本身能在H200上执行，只证明它刚才使用的那部分设备代码可用。若连初始化都没通过，先回查设备分配、驱动和机内互连的就绪情况。
