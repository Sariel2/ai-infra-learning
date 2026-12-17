# 容器进阶04　进程号变了，回环地址也指向了别处？

假设你在八卡A100机器上查服务。容器里的启动日志说自己是1号，宿主机上Docker却报告主进程号是6210。你又看到宿主机把18000端口发往容器的8000，容器里的客户端连自己的18000却失败了。换到八卡H200机器上，端口现象一样，主进程号变成了别的数。要查哪条记录，才能确定有没有连错服务？

沿用[第03节的启动过程](03-containerd与runc.md)，两台Linux主机各自运行一个名叫`lesson-vllm`的八卡容器。我们用独立的PID、挂载、网络、IPC、UTS和cgroup命名空间，在宿主机本地使用Docker，未开启用户编号重映射。进程号和检查结果都是练习值。先把观察点固定在A100这台。

## 运行时怎样告诉内核，哪些对象应当分开

想想后端服务里的同名键。两个哈希表都能用1这个键，各自取出不同对象。Linux里的命名空间（Namespace）也能让同一个名字随查找范围改变含义。但每种资源有自己的查找方式。进程号按层级分配，文件名要走挂载树，网络端口要在特定的网络环境里找套接字。

从[Moby v27.5.1生成的配置](https://github.com/moby/moby/blob/v27.5.1/daemon/oci_linux.go)里找`setNamespace`。运行时读到[OCI的namespaces数组](https://github.com/opencontainers/runtime-spec/blob/v1.2.0/config-linux.md#namespaces)时，会逐类决定。表里三行是互斥的选择。

|一种类型在配置里怎样出现|运行时要满足的条件|网络例子|
|---|---|---|
|列出类型，未给路径|准备一个新的命名空间|给容器单独的网络环境|
|列出类型，附现成的命名空间路径|把进程放进路径指向的对象|两个进程加入同一网络，端口可能冲突|
|没列这个类型|继承运行时的相应命名空间|在本例的宿主机网络模式下共享主机网络|

**图1　创建进程时，哪些关系留在内核里**

```mermaid
flowchart TD
A["运行时读各类配置"] -->|新建或加入| B["准备启动的任务"]
B -->|关联多类视图| C["内核的nsproxy"]
B -->|保存身份| D["任务凭据"]
B -->|分配编号| E["进程编号对象"]
C -->|例如| F["挂载树与网络环境"]
D -->|关联| G["用户命名空间"]
E -->|按层取值| H["外层6210与内层1"]
```

内核用`task_struct`记录任务。沿Linux v6.8的[copy_namespaces](https://github.com/torvalds/linux/blob/v6.8/kernel/nsproxy.c)看，任务可以继续引用一组现成的命名空间，也可以换一组引用。[nsproxy](https://github.com/torvalds/linux/blob/v6.8/include/linux/nsproxy.h)里有挂载、网络和IPC等对象的指针。用户命名空间跟[任务凭据](https://github.com/torvalds/linux/blob/v6.8/include/linux/cred.h)走。一个进程可以和宿主机共用用户编号，同时有自己的主机名、挂载树和端口。

内核提供几种不同的操作。`clone`可以创建子任务时指定哪些命名空间要新建，`unshare`可以让调用者脱离原先共享的环境，`setns`可以借一个文件描述符加入已有的命名空间。PID有个特别容易看错的地方。调用[unshare](https://man7.org/linux/man-pages/man2/unshare.2.html)创建新PID命名空间后，调用者自己的PID不会变成1，新空间给接下来创建的子进程使用。上面那个结构里相应成员才会叫`pid_ns_for_children`。读[runc v1.2.4的nsexec](https://github.com/opencontainers/runc/blob/v1.2.4/libcontainer/nsenter/nsexec.c)时，可以带着这个理由去找后面那次派生。

## 6210和1怎样指向同一个进程

[内核的PID结构](https://github.com/torvalds/linux/blob/v6.8/include/linux/pid.h)保存各层的编号和对应命名空间。假设容器只有一层PID隔离，启动时没有额外的初始化程序。容器初始进程通过`execve`换成vLLM入口程序，保留原来的进程号。稍后创建工作进程，它们各自也能在两层找到编号。

**图2　先选观察位置，再读同一行进程记录**

```mermaid
flowchart TD
A["同一台宿主机"] -->|查初始进程| B["外层进程号6210"]
A -->|查一个工作进程| C["外层进程号6247"]
B -->|向内读一层| D["容器进程号1"]
C -->|向内读一层| E["容器进程号12"]
D -->|负责入口工作| F["服务主进程"]
E -->|负责部分计算| G["某个GPU工作进程"]
```

从宿主机挂载的`/proc`读两个进程的`status`，练习里的[NStgid字段](https://man7.org/linux/man-pages/man5/proc_pid_status.5.html)依次为`6210 1`和`6247 12`。第一列从挂载这个proc文件系统时所在的PID命名空间算起。容器内的`/proc`如果按内层重新挂载，看到的记录就从内层开始。把工作进程号12拿去宿主机直接找，可能碰到完全无关的进程。

这里的1号还承担[PID命名空间初始进程](https://man7.org/linux/man-pages/man7/pid_namespaces.7.html)的职责。假如工作进程派生了子进程又先退出，且中间没有更近的接管者，孤儿会被1号收养。它要在子进程退出后调用等待接口回收状态。若1号自己先退出，内核会强制终止这个空间里余下的进程。排查八个工作进程同时消失，应该把主进程退出时刻也找出来。

Docker[停止容器](https://docs.docker.com/reference/cli/docker/container/stop/)通常先给主进程发送`SIGTERM`，可由配置改变。1号对普通信号有特殊规则，应用要装好处理函数，再安排停止接单、处理未完成请求、通知并等待子进程。若另加[--init](https://docs.docker.com/reference/cli/docker/container/run/#init)，初始进程改由小型初始化程序担任，负责转发信号和回收进程。业务请求如何收尾仍由服务决定。

## 为什么同样写回环地址，却连到不同地方

看命令里的`-p 127.0.0.1:18000:8000`。左边描述宿主机发布点，右边是容器端口。假设服务在容器内监听全部本地IPv4地址的8000端口，使用Docker的桥接网络。[网络命名空间](https://man7.org/linux/man-pages/man7/network_namespaces.7.html)各自有回环接口、网络设备、路由和套接字。一个进程访问回环地址时，先留在自己所在的网络里。

**图3　宿主机走端口发布，容器里的客户端可以直接走回环**

```mermaid
flowchart TD
A["宿主机客户端"] -->|连接本机18000| B["宿主机发布点"]
B -->|转发到容器地址| C["网桥与虚拟网卡对"]
C -->|进入容器网络| D["容器网卡上的8000"]
E["容器内客户端"] -->|连接本机8000| F["容器回环上的8000"]
D -->|匹配监听| G["同一个服务套接字"]
F -->|匹配监听| G
```

虚拟网卡对（veth）有相连的两端，一端接在宿主机网桥，另一端在容器网络中。送入一端的包由另一端接收。端口发布可以涉及地址转换，也可能由用户态代理转接。以本机连接由[Moby的TCP代理](https://github.com/moby/moby/blob/v27.5.1/cmd/docker-proxy/tcp_proxy.go)处理为例，代理接到客户端连接后，再向容器地址的8000建立第二条连接，在两者间转发字节。抓到两次握手时，先看是不是代理的两侧。只做地址转换的路径没有这次代理拨号。

|客户端在哪里|它去哪里|在题设下能推到哪一步|
|---|---|---|
|宿主机|自己的回环18000|经发布点到容器地址8000，还要看转发与监听是否正常|
|容器内|自己的回环8000|可匹配监听全部本地IPv4地址的套接字|
|容器内|自己的回环18000|这里没设监听，也没有直接经过宿主机的发布点|
|宿主机|自己的回环8000|没有为本容器发布这个端口，若有回应还得确认来自谁|

现在只改一个条件，服务改成仅监听容器回环8000。容器里自检仍能成功，发往容器网卡地址的连接却找不到对应监听。先查[监听地址的含义](https://man7.org/linux/man-pages/man7/ip.7.html)和[桥接网络](https://docs.docker.com/engine/network/drivers/bridge/)，再追[内核收包](../../08-Linux与服务器操作系统/内核与推理请求/02-网卡收包与TCP.md)。哪怕八张GPU全部正常，这个请求也到不了分词器。

本卷选旧版源码方便对照。按[Docker端口发布说明](https://docs.docker.com/engine/network/port-publishing/)，28.0.0以前的版本存在同一二层网络上的其他主机也能访问回环发布端口的情况。不要把这份旧版题设当成访问控制方案。

## 共享文件、共享内存和共享编号分别看哪里

假设前端和工作进程都能打开`/weights/config.json`，却找不到对方创建的共享对象。先问一句，双方用哪个接口创建和打开它？

**图4　同一个名字，要到哪张表或哪棵目录树里找**

```mermaid
flowchart TD
A["检查进程间共享"] -->|系统V共享内存| B["按IPC标识查找"]
A -->|POSIX共享内存| C["按名字打开对象"]
A -->|模型配置文件| D["按文件路径打开"]
B -->|核对| E["IPC命名空间"]
C -->|常见Linux实现| F["共享内存挂载"]
D -->|核对| G["权重绑定挂载"]
```

|要访问的对象|第一步看什么|还缺哪项证据|
|---|---|---|
|`/weights/config.json`|挂载命名空间中的目录树，绑定挂载覆盖了镜像的同名路径|两进程看到的源文件、访问权限和打开时刻|
|System V共享内存段|IPC命名空间中的标识和权限|该段是否仍然存在，进程能否附加|
|`shm_open`按名字打开的对象|Linux上通常在`/dev/shm`对应的tmpfs中查找|双方是否看见同一挂载，名字是否已删除|
|主机名|UTS命名空间|字符串相同仍可能是两个独立对象|
|用户编号0|[用户命名空间的编号映射](https://docs.docker.com/engine/security/userns-remap/)|[有效能力](https://docs.docker.com/engine/security/)、文件权限及其他安全策略|
|`/proc/self/cgroup`中的根路径|[cgroup命名空间](https://man7.org/linux/man-pages/man7/cgroup_namespaces.7.html)选择的观察起点|父组的限制仍可能生效|

[IPC命名空间](https://man7.org/linux/man-pages/man7/ipc_namespaces.7.html)隔离System V IPC与POSIX消息队列。[POSIX共享内存](https://man7.org/linux/man-pages/man7/shm_overview.7.html)则要沿挂载去找。即使两个进程的IPC命名空间相同，若它们从不同的`/dev/shm`挂载按名字查找，仍可能拿到不同对象。已经持有打开的描述符或映射，又可以在名字被删除后继续使用原对象。

## 只读实验　哪些对象和宿主机相同

在有权限、已运行本例容器的Linux实验机上执行。要求连接本机Docker，当前Shell就在宿主机的初始命名空间。这里用[Docker的格式化查询](https://docs.docker.com/reference/cli/docker/inspect/)取得主进程号和启动时间，只打印比较结果。途中容器重启或权限不足时舍弃本次观察。

```bash
(
  set -eu
  snapshot() {
    docker inspect --type container --format '{{.State.Pid}} {{.State.StartedAt}}' lesson-vllm
  }
  first=$(snapshot)
  pid_number=${first%% *}
  test "$pid_number" -gt 0
  for kind in pid mnt net ipc uts user cgroup
  do
    host_ns=$(stat -Lc '%d:%i' "/proc/$$/ns/$kind")
    service_ns=$(stat -Lc '%d:%i' "/proc/$pid_number/ns/$kind")
    if test "$host_ns" = "$service_ns"
    then
      echo "$kind 相同"
    else
      echo "$kind 不同"
    fi
  done
  test "$first" = "$(snapshot)" || echo "容器已变化，舍弃此次结果"
)
```

同一Linux实例同一时刻，跟随命名空间链接后比较[设备号和inode号](https://man7.org/linux/man-pages/man7/namespaces.7.html)，可以判断两进程是否引用同一个对象。按本节假设，`user`相同，其余六类不同。换到H200机器上重新做一次，只对照结果和配置，不跨机器比较inode数字。

**追问**　两台机器都得到相同的七行结果，是否说明工作进程能用相同的CPU时间和内存？

**答案**　结果只说明每台机器上服务与本机Shell共享了哪些视图。哪怕两边容器里都把自己的控制组看成根，宿主机仍能给它们设置不同的上限。下一节从[控制组和资源计费](05-Cgroups与资源账本.md)算起。
