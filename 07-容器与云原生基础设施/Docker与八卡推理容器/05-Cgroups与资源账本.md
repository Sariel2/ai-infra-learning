# 容器进阶05　八张GPU都空着，谁把前端拦在CPU上？

沿用[第04节](04-Namespace与进程隔离.md)的八卡容器。假设工作进程刚准备好，前端要把一条请求交给引擎。主机还有空闲CPU，GPU在等输入，前端线程明明已经醒了，却迟迟没再运行。你从启动命令里找出三个数字。

```text
--cpus 4 --memory 32g --shm-size 8g
```

八个工作进程各有四个CPU可用吗？主机内存能用到40GiB吗？假如只看容器内`/proc/self/cgroup`，里面又只写了`0::/`，谁还会限制它？

先把这三个问题放在同一张表里。两台服务器各跑一个副本，控制组用Linux cgroup v2的普通进程分组方式。这里按教学条件演算，现场先查实际生效值。

|命令给出的条件|限制落在哪儿|谁一起用|
|---|---|---|
|`--cpus 4`|一定周期内允许消耗的CPU执行时间|同组的前端、引擎、工作进程和辅助线程等|
|`--memory 32g`|控制组主机内存硬限制，本例32GiB|本组及下级组被计入的内存，包括部分共享页和文件页|
|`--shm-size 8g`|本例私有`/dev/shm`所用tmpfs的容量上限|用这处挂载创建共享对象的各进程|

## 进程怎么找到自己的控制组

Linux的控制组（cgroup）是一棵树。每个控制器负责一类资源。上级在`cgroup.subtree_control`中启用相应控制器，才能对直接下级细分这种资源。检查时若找不到某项文件，先问本层是否有控制器、是否站在真正的根目录、有没有读取权限。

Docker把资源条件交给运行时。沿[OCI配置的cgroupsPath和resources](https://github.com/opencontainers/runtime-spec/blob/v1.2.0/config-linux.md)往下读，前者指向分组位置，后者描述要施加的条件。runc可以借助[systemd管理组](https://github.com/opencontainers/runc/blob/v1.2.4/libcontainer/cgroups/systemd/v2.go)，也有[直接管理cgroup文件的实现](https://github.com/opencontainers/runc/blob/v1.2.4/libcontainer/cgroups/fs2/cpu.go)。不要靠拼接容器名称猜目录。

**图1　一个前端和八个工作进程怎样共用一份额度**

```mermaid
flowchart TD
A["宿主机控制组树"] -->|划给一组服务| B["上级组"]
B -->|共同受限| C["八卡推理容器组"]
B -->|共同受限| D["同级的另一组"]
C -->|包含| E["前端和引擎"]
C -->|包含| F["八个GPU工作进程"]
E -->|使用CPU| G["该容器的时间总量"]
F -->|使用CPU| G
```

启动阶段，容器进程被安排在相应组内。之后它按常规方式派生子进程时，子进程继承当时的组归属，除非另有安排。内核通过任务关联的[css_set](https://github.com/torvalds/linux/blob/v6.8/include/linux/cgroup-defs.h)找到各控制器的状态。线程运行时，调度器能把它消耗的CPU时间记到对应组。分配内存页时，内存控制器也有相应的计费路径。

两台机器都显示`0::/`，可能只是[私有cgroup命名空间](https://man7.org/linux/man-pages/man7/cgroup_namespaces.7.html)把各自的组当作路径起点。把图1中容器上面的部分遮住，能看到的路径变短了，父组限制仍在。

## 第四十毫秒唤醒，为什么一台能跑，另一台不能

在Docker CLI中，`--cpus 4`会按[十亿分之一CPU的单位](https://github.com/docker/cli/blob/v27.5.1/opts/opts.go)表示成四十亿。看[Moby的getCPUResources](https://github.com/moby/moby/blob/v27.5.1/daemon/daemon_unix.go)，它选取100000微秒作为周期，再按比例算出400000微秒额度。如果平台按这个值落地，看到的`cpu.max`就是`400000 100000`。

拿一只表计经过的时间，再给每个运行中的线程各放一只表。八个线程同时占满八个逻辑CPU，墙上那只表走了1毫秒，另外八只表加起来走了8毫秒。调度器限制的正是后面这个总量。

**图2　两台机器的容器额度相同，先用完的却可能是上一级**

```mermaid
flowchart TD
A["周期开始"] -->|A机同级空闲| B["本组八线程并行"]
A -->|H机两组都忙| C["两组合计十六线程"]
B -->|运行40毫秒| D["本组已用320毫秒"]
C -->|运行37.5毫秒| E["上级已用600毫秒"]
D -->|还剩80毫秒| F["前端有资格竞争CPU"]
E -->|本组还剩100毫秒| G["仍受上级节流"]
```

假设A100和H200机器上各有足够多的空闲逻辑CPU。两台上级组都允许每100毫秒使用600毫秒CPU时间，同级另一组和推理组各有400毫秒。两组周期对齐，前端暂时睡眠。先忽略突发额度、分发粒度、其他竞争和阻塞。

|如果一直按当前速度消耗|本组花完额度所需时间|上级花完额度所需时间|先遇到哪个限制|
|---|---|---|---|
|A机，只有本组8个线程忙|400÷8＝50毫秒|600÷8＝75毫秒|本组在50毫秒先停，后面不再按原速消耗|
|H机，另一组也有8个线程忙|400÷8＝50毫秒|600÷16＝37.5毫秒|上级先停，两组都受影响|

现在把前端唤醒放在第40毫秒。A机的前端可以参加竞争，仍需等调度器挑中。H机上的前端即使有逻辑CPU可用，也可能还要等60毫秒，直到下个周期补充额度。假如容器从4份CPU时间增加到5份，上级仍在37.5毫秒耗尽，结论没变。

真实内核按需把时间从组的总额度分给不同CPU上的局部运行队列。分到某个CPU的份额用完，它会尝试再取。取不到时，可沿[throttle_cfs_rq](https://github.com/torvalds/linux/blob/v6.8/kernel/sched/fair.c)查看调度器怎样暂时停止分配执行机会。额度补充后才能解除相应的限制。分配和归还以一定粒度进行，所以表里的37.5毫秒只是[带宽控制](https://docs.kernel.org/6.8/scheduler/sched-bwc.html)的理想化算例。

|要分清的条件|读什么|它能解释什么|
|---|---|---|
|能去哪些CPU|`cpuset.cpus.effective`与线程允许列表|若最多同时用两颗逻辑CPU，100毫秒里最多消耗约200毫秒|
|竞争时如何分配|`cpu.weight`|同级组争用同一批CPU时的相对权重，空闲时不保证固定比例|
|什么时候会被节流|沿上级逐层查`cpu.max`和`cpu.stat`|本层还有余额，上级仍可暂停整个分支|
|谁实际受到了影响|目标线程唤醒与切入记录、同期各层的统计增量|单个组的累计节流时间不能代替某条请求的等待时间|

## 为什么还有4GiB共享空间，也可能放不进3GiB数据

再看一次独立的练习。H机上某进程用[shm_open](https://man7.org/linux/man-pages/man3/shm_open.3.html)建立共享对象，设定长度，把它映射进虚拟地址空间。其他进程也可以映射同一对象。对常规按需分配的页，设好长度后，实际写入才逐步需要新的存储页。八个进程映射同样的3GiB，并不意味着立即多出24GiB物理页。

**图3　写进共享对象的一页会同时影响两处读数**

```mermaid
flowchart TD
A["进程写入一张新页"] -->|文件需要空间| B["检查tmpfs容量"]
A -->|内存需要计费| C["检查控制组与上级"]
B -->|本次仍有空间| D["允许新增文件数据"]
C -->|额度可能不够| E["尝试回收已有页"]
D -->|需要同时满足| F["新页可供进程使用"]
E -->|回收后够用| F
E -->|仍无法满足| G["分配失败或内存不足处理"]
```

图里两支表示不同约束，实际调用顺序还取决于分配路径。`--shm-size 8g`给[tmpfs](https://docs.kernel.org/6.8/filesystems/tmpfs.html)设置了一个上限，启动时没有给它提前保留8GiB物理内存。下表把文件系统占用和内存统计换成GiB。假设这些共享页都驻留在主机内存，计入本组，不考虑交换。

|观察位置|当前用量|应该怎样算|
|---|---|---|
|`/dev/shm`挂载|已用4，上限8|再写3后占7，从挂载容量看放得下|
|`memory.current`|30，上限32|再增加3要到33，至少还得腾出约1|
|`memory.stat`中的`anon`、`file`和`kernel`|18、11、1|简化后合计30，实际采样各项可能不完全同步|
|同一份统计里的`shmem`|4|这4已经算进`file`，不能再加一次|
|同一份统计里的`inactive_file`|6|Linux上按v2口径显示的`docker stats`用量约为30减6，得到24|

用[Docker统计口径](https://docs.docker.com/reference/cli/docker/container/stats/)可以解释24和30为什么都成立。拿32减24得出“还剩8GiB随便用”，就假设6GiB缓存都能立刻回收。实际上，脏页可能要先写回，刚回收的权重页也可能很快又被访问。在[内存计费实现](https://github.com/torvalds/linux/blob/v6.8/mm/memcontrol.c)里跟读`try_charge_memcg`，看计费失败后为什么会尝试回收和重试。

查[内存控制器的统计](https://docs.kernel.org/6.8/admin-guide/cgroup-v2.html)时，超过`memory.high`会带来节流和回收压力。触及`memory.max`且回收仍无法满足分配时，可能进入组内内存不足处理。观察`memory.events`的`high`、`max`、`oom`、`oom_kill`增量，再核对时间和受影响进程。默认还包括下级事件。单凭上面的33GiB估算，推不出某个进程一定被杀。

回到命令，`--memory 32g`与`--shm-size 8g`不能相加成40GiB主机内存。这里也没有显式限制交换空间。按[Docker的交换空间规则](https://docs.docker.com/engine/containers/resource_constraints/)，若宿主机配置了交换空间，容器仍可能使用它。v2要另看`memory.swap.current`和`memory.swap.max`，并核对上级与全机余量。能换出一部分页，不代表访问这些页时还能保持原来的响应时间。

## 既然显存不在这32GiB里，控制组还管GPU吗

`/dev/nvidia0`是一项字符设备入口。应用尝试打开它，路径要能找到，权限要允许，设备访问策略也要通过。对普通独立显存的A100和H200，主机内存控制器无法替你把单卡显存分成八份。反过来，驱动使用的部分主机缓冲区仍可能增加主机内存压力。

**图4　从看到设备文件到真正分配显存**

```mermaid
flowchart TD
A["进程准备使用GPU"] -->|查找路径| B["找到设备节点"]
B -->|通过各项访问检查| C["驱动接受打开请求"]
C -->|用户库和驱动配合| D["建立计算上下文"]
D -->|申请显存| E["检查设备可用容量"]
E -->|空间够且申请成功| F["得到显存缓冲区"]
E -->|无法满足| G["设备分配失败"]
```

|遇到的现象|下一项证据|容易走错的方向|
|---|---|---|
|创建线程失败|查`pids.current`、`pids.max`和`pids.events`，线程也占任务名额|数到八个工作进程就认定只用了八个名额|
|能看到设备但打开失败|查节点权限、访问策略与驱动状态|先把主机内存上限调大|
|已经能做小计算，大批次申请显存失败|查各卡峰值、权重、缓存和工作区|拿`/dev/shm`剩余量估算显存|

[v1设备控制器](https://docs.kernel.org/6.8/admin-guide/cgroup-v1/devices.html)使用`devices.allow`等文件。v2的设备控制依靠挂到组上的BPF程序，按设备类型、主次设备号和访问方式等决定是否允许操作。没有v1那组文件，不能推断任何进程都能打开GPU。还要结合[工具链记录的设备访问问题](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/troubleshooting.html)核对运行时怎样添加设备。

## 只读实验　从初始进程查到上级组

仅用于本机Docker、宿主机初始命名空间、统一v2层级完整挂载在`/sys/fs/cgroup`的Linux练习环境。确认`lesson-vllm`是获准观察的实例。脚本不打印控制组路径。先查容器初始进程所在组，若工作进程另行分组，还要分别核实。

```bash
(
  set -eu
  snapshot() {
    docker inspect --type container --format '{{.State.Pid}} {{.State.StartedAt}}' lesson-vllm
  }
  first=$(snapshot)
  pid_number=${first%% *}
  test "$pid_number" -gt 0
  root=/sys/fs/cgroup
  test "$(stat -fc %T "$root")" = cgroup2fs
  group=$(awk '/^0::/ {print substr($0,4)}' "/proc/$pid_number/cgroup")
  case "$group" in
    *..*|/|"") exit 1 ;;
    /*) current="$root$group" ;;
    *) exit 1 ;;
  esac
  depth=0
  while test "$current" != "$root"
  do
    test -d "$current"
    echo "向上 $depth 层"
    for item in cpu.max cpu.stat memory.current memory.max memory.events pids.events
    do
      if test -r "$current/$item"
      then
        echo "$item"
        cat "$current/$item"
      else
        echo "$item 缺测"
      fi
    done
    current=$(dirname "$current")
    depth=$((depth + 1))
  done
  test "$first" = "$(snapshot)" || echo "容器已变化，舍弃此次结果"
)
```

在同一观察窗的开始和结束各读一次，同一实例同一路径逐层比较。容器重启、被迁移到其他组、文件读不到或计数重新开始时，放弃对应差值。多层读取有先后，不能当成精确到同一微秒的快照。

**练习**　如果H机的上级`nr_throttled`增加，本组却没增加，能否排除CPU限流？能否断定本次请求就慢在CPU？

**答案**　两种结论都下得太早。上级可以先耗尽额度。也有可能它在这条请求完成之后才耗尽。先按[线程调度课](../../08-Linux与服务器操作系统/内核与推理请求/03-线程唤醒与CPU调度.md)对齐目标线程记录，再找同期的上级节流证据。接着进入[NVIDIA容器工具链](06-NVIDIA容器工具链.md)，看设备入口和用户态库是怎样出现在容器里的。
