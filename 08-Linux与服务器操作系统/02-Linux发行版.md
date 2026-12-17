# 第02章　两台机器都叫Linux，安装包为什么不通用？

手里有一份已经通过应用测试的程序，文件名里带`amd64`。准备把它从一台八卡A100机器搬到另一台八卡H200机器。有人说“目标卡也是英伟达，直接用吧”。先把机器名里的显卡型号遮住。还能说出程序要由哪种CPU执行、由哪个系统加载、依赖哪一版库吗？

这两台机器只确认了显卡资源。下面拿Ubuntu Server 24.04 LTS做练习，CPU架构、系统和软件版本均按题设给出，现场需要另查。

## 同一个Linux名字下面，有几套版本号

上章读文件时，内核提供系统调用。平常敲命令用的Shell、管理软件的工具、C运行库和启动服务的程序都在用户空间。把一批内核、用户空间程序、安装介质和软件仓库按版本组织起来，提供维护和更新，就有了我们平常说的Linux发行版。

把使用场景分开看更容易。笔记本上启动一台完整的虚拟机，虚拟机可以引导自己的内核。改成在Linux主机上直接启动普通Linux容器，容器通常带来自己的目录树和运行库，系统调用仍由宿主机内核处理。换到使用单独虚拟机的容器运行方式，先查清是哪一层内核在服务这个进程。

**图1　为什么在容器里能同时读到两套系统信息**

```mermaid
flowchart TD
A["容器中的命令"] -->|读文件| B["容器目录树"]
A -->|问内核| C["当前运行的内核"]
B --> D["用户空间发行版"]
C --> E["内核发布号"]
```

假设工作节点的用户空间来自RHEL，容器镜像来自Ubuntu。进入容器看`/etc/os-release`，读到Ubuntu很正常。再执行`uname -r`，可能看到工作节点所用的内核发布号。这两份结果可以同时成立。给宿主机驱动找匹配的内核头文件时，只看容器里写着的Ubuntu版本就很容易找错。

## 先辨认眼前这个环境

在获准查看的Linux环境里执行。先手写一列“命令在哪儿运行”，例如虚拟机控制台或测试容器。不要把整份主机信息贴出去。

```bash
if test -r /etc/os-release
then
  grep -E '^(ID|VERSION_ID|ID_LIKE)=' /etc/os-release
else
  grep -E '^(ID|VERSION_ID|ID_LIKE)=' /usr/lib/os-release
fi
uname -r
uname -m
for tool in apt dpkg dnf rpm
do
  command -v "$tool" || printf '%s 未在命令搜索路径中找到\n' "$tool"
done
```

[发行版标识的约定](https://www.freedesktop.org/software/systemd/man/latest/os-release.html)允许有些字段缺省。优先读`/etc/os-release`，没有再看备用位置。遇到特别小的容器镜像，甚至可能没有Shell、grep或这两份文件。此时回到镜像构建记录查基础镜像和包清单。

|读到的字段|能回答|不能从这里得出|
|---|---|---|
|ID与VERSION_ID|眼前这套用户空间自报的发行版和版本|宿主机也是这个版本|
|ID_LIKE|系统之间的亲缘关系线索|每个软件包都可以互换|
|[uname -r](https://man7.org/linux/man-pages/man1/uname.1.html)|运行内核的发布号|GPU内核模块已匹配并成功加载|
|uname -m|当前环境报告的机器架构|显卡代次、某条CPU扩展指令一定可用|
|command -v|当前Shell能否找到这个命令|对应软件仓库在线，或者当前有安装权限|

`x86_64`在Debian系常对应包架构名`amd64`，`aarch64`常对应`arm64`。有了这组对应关系，就能看懂为什么一台用英特尔CPU的机器也会选名叫amd64的包。再查`dpkg --print-architecture`，可以对照这套包系统的主架构。交叉构建、多架构用户空间和模拟执行可能让几份结果不同，别只凭一行输出下结论。

## 发行版之间，哪种差异值得关心

|发行版|从哪里认出它的发布方式|接手服务时先核对什么|
|---|---|---|
|[Debian](https://www.debian.org/releases/)|同时维护stable、testing和unstable等分支|实际发行代号和已启用的软件源，防止把移动的分支名当作固定版本|
|[Ubuntu](https://ubuntu.com/about/release-cycle)|有长期支持版LTS和中间版本|具体版本、所需包的维护范围，驱动是否支持这套内核|
|[RHEL](https://docs.redhat.com/en/documentation/red_hat_enterprise_linux/9/html/managing_software_with_the_dnf_tool/index)|这里用RHEL 9的DNF文档认工具和仓库|版本、仓库可用性、厂商支持范围|
|[Rocky Linux](https://rockylinux.org/)|面向企业Linux兼容性的社区发行版|供应商是否明确覆盖该发行版和版本|
|[CentOS Stream](https://www.centos.org/centos-stream/)|更新沿RHEL开发方向提前交付|分清旧CentOS Linux与Stream的发布关系，核对实际包修订|

对初学者，我建议先固定一套Ubuntu练习环境。第03章的安装界面和后续软件管理命令可以连续复用。若接手的是已有RHEL平台，直接在同版本测试环境里练更合适。把[APT和dpkg](https://documentation.ubuntu.com/server/how-to/software/package-management/)的命令机械改写成DNF和RPM，仍然解决不了包名、依赖版本和仓库授权的差异。

## 程序文件明明在，为什么还说找不到

设有一个专为某套x86_64环境构建的动态链接程序。为了让CPU执行它，内核要认出文件格式，并且按照文件里的记录找到动态加载器。加载器再去解析程序依赖的共享库。按[执行程序的错误条件](https://man7.org/linux/man-pages/man2/execve.2.html)，可执行文件存在，指定的解释器缺失，启动仍会报告找不到文件。

如果授权的测试环境已经有`readelf`，可拿系统自带的程序练习。命令只读文件，不运行待检查的程序。

```bash
readelf -h /usr/bin/env
readelf -l /usr/bin/env | grep -i interpreter
readelf -d /usr/bin/env | grep NEEDED
```

看第一份输出里的Machine，再看第二份有没有解释器路径，最后看直接依赖项。如果程序本来就是静态链接，可能没有后两类记录。这份清单也不包含所有运行时临时打开的插件。

现在换一道题。假设A机和H机都是x86_64，两边用同一份容器镜像，CPU算式都能通过，只有H机加载GPU算子时报错。还要重做整套发行版迁移吗？

我会先保留这份镜像，沿[驱动安装指南](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/introduction.html)核对节点发行版、运行内核和已加载驱动，再查运行时交付给容器的设备与库。若只有某个算子失败，接着看它是否带有适合对应GPU的实现。[容器里的GPU](../07-容器与云原生基础设施/05-容器里的GPU.md)有现成的小算式。先在两边做同一个最小检查，才能知道差异从哪一层开始。
