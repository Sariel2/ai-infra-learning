# 哪个网口离GPU最近，线又插到了哪里

先想一个值班时会遇到的问题。A100节点上的第3张卡跨机传输很慢，同事请你检查它对应的线。你走到机器背后，能不能从左往右数到第三根就拔？不能。先放下手里的线。GPU序号、操作系统里的设备名、机箱印字和交换机端口各自编号，重启、维护和容器的可见设备列表还会改变其中一些编号。

这节课只做一件事。在两台八卡机上，分别找出**这个进程看见的GPU，离哪个RDMA端口近，这个端口的另一头在哪里**。把答案写成一行，逐列注明证据来源。不需要停机，也无需改端口模式。

## 看两张背板图，先排除不该测的口

![DGX A100背面集群网卡和存储网卡的槽位](https://docs.nvidia.com/dgx/dgxa100-user-guide/_images/network-ports.png)

英伟达手册原图 · DGX A100背面集群网卡和存储网卡的槽位　[看原图](https://docs.nvidia.com/dgx/dgxa100-user-guide/_images/network-ports.png) · [出处](https://docs.nvidia.com/dgx/dgxa100-user-guide/introduction-to-dgxa100.html)

在图里找出计算集群用的接口，再看存储用的接口。假设有人把存储流量很大的那块卡交给你测训练带宽，网络可能很通畅，训练却根本没走它。要先把布线用途和机器上的设备对应起来。

![DGX H100与H200的网卡模组分解和端口映射](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/network-modules-2.png)

英伟达手册原图 · DGX H100与H200的网卡模组分解和端口映射　[看原图](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/network-modules-2.png) · [出处](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)

再看这张拆解图。追一根外部线到模块，再沿模块的连接找到适配器。外面能数到的插座、里面的控制器和系统列出的设备没有固定的一一对应关系。两幅图分别来自DGX参考整机。现场若是其他厂商的八卡机，先拿到对应型号和装配选件的背板图，再认槽位。只凭A100或H200这几个字，连有几条计算链路都定不下来。

## 第一步，把GPU和RDMA设备放回同一棵PCIe树

在各自的Linux宿主机上读下面几项。需要已经装好NVIDIA驱动、iproute2、pciutils和RDMA用户态工具。先在本机查看，原始结果包含设备标识和地址，不要贴到公开笔记。

```bash
nvidia-smi --query-gpu=index,pci.bus_id --format=csv
nvidia-smi topo -m
rdma link show
ibv_devices
lspci -D -t
```

一块PCIe设备可能把不同功能分别交给系统管理。地址`domain:bus:device.function`依次是域、总线、设备和功能号，常简称BDF。驱动打印的域可能补了不同数量的前导零。比较时按十六进制数对齐每一段，保留域和最后的功能号。只看总线号会把两个域里的设备误合并。容器中CUDA的第0张卡可能是宿主机的第5张，应用须按实际可见列表和PCI地址对齐。MIG实例还需要用本地的实例映射区分，同一物理卡上的实例共享PCI位置。

在`topo -m`矩阵里找对应的GPU行，沿列读到NIC，再看下方的图例把NIC编号翻译成设备名。不同驱动展示的网卡范围有差异。没有NIC列时回到PCI树，分别沿GPU和网卡的上游桥向上找第一次相交的地方。

|矩阵里读到的符号|数据可能越过哪些部件|还要查什么|
|---|---|---|
|PIX、PXB|PIX最多过一个PCIe桥，PXB要过多个PCIe桥，路径不经过PCIe主机桥|两块设备各自和共享上游的链路宽度、速率|
|PHB|会经过PCIe主机桥|根端口归属、平台点对点访问能力|
|NODE、SYS|NODE在同一NUMA节点的主机桥间穿越，SYS还跨NUMA节点互连|进程和内存放在哪边，是否有更近的空闲网卡|
|NV后接数字|GPU之间有聚合的NVLink连接|看网卡列另找出机路径，不能从NV数字读出网速|

距离只说明经过的部件。即使PIX最近，端口接错网络、上游降宽或GPU内存注册失败，仍可能完全用不上它。反过来，NCCL也可能先借另一张GPU出机。有关矩阵范围可查[NVIDIA系统管理接口](https://docs.nvidia.com/deploy/nvidia-smi/index.html)，实际选路见[第9章的通道与网卡](../09-智算网络与RDMA/12-NCCL怎样选通道和网卡.md)。

## 第二步，从设备找到端口和以太网接口

从[rdma link的输出](https://man7.org/linux/man-pages/man8/rdma-link.8.html)抄一组设备和端口。下面的名称只是语法示例，要在两端分别换成本机值。`mlx5_0/1`斜线前是RDMA设备，后面是它的端口号。不要把1当成系统的第一张网卡。

```bash
dev=mlx5_0
port=1
base="/sys/class/infiniband/$dev"
p="$base/ports/$port"
readlink -f "$base/device"
cat "$base/device/numa_node"
cat "$p/link_layer" "$p/state" "$p/phys_state" "$p/rate"
ibv_devinfo -d "$dev" -i "$port" -v
ls "$base/device/net"
```

`readlink`解出来的路径末尾通常给出PCI功能，上一级还能一路追到上游桥。对普通PCIe网卡，可以在本机对照下面两行。`LnkCap`是能力，`LnkSta`是当前协商的速度与宽度。读不到扩展配置就标为未知。经过虚拟功能或子功能时，先在宿主机确认它和物理功能的关系，别拿虚拟功能的路径当机箱槽位。

```bash
bdf=$(basename "$(readlink -f "$base/device")")
lspci -D -s "$bdf" -vv | grep -E 'LnkCap:|LnkSta:'
```

`numa_node`为负一表示内核没有给出归属。`rate`讲的是外部链路，PCIe宽度讲的是进出主机的一侧，两者可能只有一侧降速。`link_layer`为InfiniBand时，继续核对子网和分区。显示Ethernet时，只能说明链路层是以太网。还差用于RoCEv2的地址及其绑定关系。

```bash
for entry in "$p"/gid_attrs/ndevs/*; do
  test -r "$entry" || continue
  idx=$(basename "$entry")
  printf 'index=%s netdev=%s type=%s\n' "$idx" "$(cat "$entry")" "$(cat "$p/gid_attrs/types/$idx")"
done
```

同一个端口可能有物理接口、VLAN子接口和多个地址。按相同下标把上面的类型、接口以及本地`gids`目录的地址配成一组，再与`ip -br addr`核对。地址只在本机比对。用RoCEv2时要选对接口、类型和可达的地址族。A端下标3和H端下标5有可能正好相配。只看到两个3反而没有足够证据。字段含义见[Linux内核的InfiniBand接口约定](https://github.com/torvalds/linux/blob/master/Documentation/ABI/stable/sysfs-class-infiniband)。

## 第三步，把机内证据接到机外

沿BDF查整机槽位表和布线标签。以太网在已启用邻居发现时可对照LLDP的本地口与对端口，IB在获得查询权限后可对照子网管理器的链路清单。对直连线，两端各查一次标签。对交换网络，核到的是相邻交换口，还需查交换机之间的连线和转发表。邻居缺失时先写未知，不能凭编号猜对端。

|合成记录|进程与宿主GPU|本地近端口|现场查到的去向|能否作为一对|
|---|---|---|---|---|
|A端|可见0对应宿主2|NIC1，PIX，端口1|计算网第三条rail，叶交换机甲下行口7|待查H端|
|H端第一条|可见0对应宿主6|NIC1，PIX，端口1|独立的存储网|不能用|
|H端第二条|仍是宿主6|NIC4，PXB，端口1|计算网第三条rail，叶交换机甲下行口9|值得验证|

这里的rail指按布线划分的并行网络路径。两端同属一条rail，只证明设计上应能相遇。现在还差协议检查和实际收发。每多一条可选路径，就给表格再添一行，带上采样时间、方向和证据。八张GPU共享四个网口时，应保留八行GPU映射，算总带宽时却只能给四个独立端口计数。

**合上表再想一次。** 如果改了应用的可见卡顺序，机箱上的线没动，哪些列要重新查？至少重查进程序号到物理GPU的映射，以及新GPU到网卡的距离。若同时更换了网卡或改了分拆方式，还得重建端口到交换机的映射。能指出哪一列的依据失效，下一次换卡就不用靠猜。
