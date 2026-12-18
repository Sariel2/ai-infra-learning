# 集群进阶08　连的是80端口，谁把回答从8000端口送回来？

八卡H200节点上只有一个推理Pod。八卡A100节点上另有一个不需要GPU的客户端Pod，和推理Pod同属`infra-lab`。客户端向`lesson:80`发起一次流式补全。工程师同时在三个位置观察这条连接，发现了一个奇怪的现象。

|观察位置|看见的服务端|问题|
|---|---|---|
|A机的客户端进程|Service地址，端口80|这个地址属于哪台机器？|
|A机通向H机的出站链路|推理Pod地址，端口8000|刚才的目的地址去哪儿了？|
|H机的vLLM进程|本地端口8000，对端是客户端Pod|怎么把回复送给一个只认80端口的客户端？|

这节给三份记录配对。上过[从80端口到8000端口](../08-请求怎样到达Pod.md)的读者，可以拿纸写下四项，源地址、源端口、目的地址、目的端口。每过一站，只改发生变化的那一项或两项。

我们选Linux、IPv4、普通ClusterIP、桥接网络、节点间直接路由和kube-proxy的iptables模式。假定没有服务网格、额外地址伪装或隧道，策略允许本次访问，往返都经过A机。机器型号是教学条件，实际采用的网络方案要另查。

## 先把网线的两端接起来

时间拨回[第05节准备Pod沙箱](05-kubelet与CRI.md)时。沙箱给这个Pod准备了独立的网络命名空间。里面可以有自己的接口、路由表和端口。现在让程序在里面监听8000，它仍然缺一条通往外面的路。

沿[containerd v1.7.25的沙箱创建代码](https://github.com/containerd/containerd/blob/v1.7.25/pkg/cri/server/sandbox_run.go)看普通Linux分支。先建立网络命名空间，再调用`setupPodNetwork`，之后才为沙箱创建运行任务。vLLM的业务进程更晚才启动。客户端Pod在创建时也要准备自己的网络。

[CNI](https://github.com/containernetworking/cni/blob/v1.2.3/SPEC.md)是运行时和网络插件约定的调用方式。运行时把网络配置交给插件，另用环境变量说明这次操作和目标。试着把三项翻译成人话。

|CNI约定里的字段|本次要说明的事|弄错的后果|
|---|---|---|
|`CNI_COMMAND`|用`ADD`把这份沙箱接入网络|这一步没成功，应用容器可能还没有机会启动|
|`CNI_NETNS`|要在哪个网络命名空间配置接口|只在宿主机看到网卡，无法证明Pod里有要用的接口|
|`CNI_IFNAME`|接口进入沙箱后叫什么，例如`eth0`|Pod里的名字和它在主机上的另一端可以完全不同|

**图1　用桥接插件接入一个新Pod**

```mermaid
flowchart TD
A["运行时准备网络命名空间"] -->|请求接入| B["桥接插件找到或创建网桥"]
B -->|创建| C["一对虚拟网卡"]
C -->|主机这一端| D["接到节点网桥"]
C -->|沙箱这一端| E["成为Pod内的接口"]
E -->|插件委托分配| F["地址管理插件返回配置"]
F -->|按结果配置接口| G["Pod地址与路由就位"]
```

[veth](https://man7.org/linux/man-pages/man4/veth.4.html)成对出现。一端发出的以太网帧会从另一端收到。宿主机这一端接到Linux网桥，网桥依据目的硬件地址转发帧。假设网桥还配置了网关地址，Pod要访问本地网段以外的目的地，就可以把帧交给这个网关。到别的节点怎么走，还得由主机查路由。

在[桥接插件源码](https://github.com/containernetworking/plugins/blob/v1.7.1/plugins/main/bridge/bridge.go)的`cmdAdd`里，依次找`setupBridge`、`setupVeth`、`ipam.ExecAdd`和`ipam.ConfigureIface`。IPAM负责分配和管理地址。本例选[host-local插件](https://github.com/containernetworking/plugins/blob/v1.7.1/plugins/ipam/host-local/main.go)，它在本机保存分配记录。如果A机和H机各自在同一池里独立分配，两边都可能认为同一个地址空闲。因此本例预先分给每个节点互不重叠的网段，另有跨节点路由。单靠两座网桥不能保证跨机可达。

沙箱拆除时，运行时用`DEL`通知插件回收接口、地址等资源。若应用容器重启却仍用原沙箱，不能从新进程号推出Pod又换了一次地址。

## 谁把服务名和真正的后端接起来

把清单放到桌上。客户端只写了`lesson`，集群DNS和客户端的[搜索域](https://kubernetes.io/docs/concepts/services-networking/dns-pod-service/)让它在本命名空间找到同名Service。普通Service的地址记录给出虚拟地址。客户端下一步准备发往这个地址的80端口，DNS查询到这里已经完成。

另外一条路径从Service选择器出发。控制器找标签为`app: lesson`的Pod，读它的地址、命名端口和就绪状态。`targetPort: http`要对照Pod里名为`http`的端口声明，得到8000。控制器不会进容器验证程序到底监听了哪里。

**图2　名字、目标端口和可用后端各有来处**

```mermaid
flowchart TD
A["服务名lesson"] -->|地址查询| B["客户端获得虚拟地址"]
C["Service选择器与端口"] -->|筛选并解析| D["端点切片控制器"]
E["Pod地址和就绪状态"] -->|提供后端信息| D
D -->|维护| F["EndpointSlice"]
C -->|服务入口| G["节点上的kube-proxy"]
F -->|可选后端| G
G -->|写入| H["本机内核转发规则"]
B -->|连接80端口| I["客户端发出首包"]
H -->|决定如何转发| J["选定后端及端口"]
I -->|命中规则| J
```

代码里有两处值得停下来。先在[端点协调代码](https://github.com/kubernetes/kubernetes/blob/v1.34.0/staging/src/k8s.io/endpointslice/reconciler.go)找`getEndpointPorts`和`podToEndpoint`。再到[节点的iptables实现](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/proxy/iptables/proxier.go)看`syncProxyRules`怎样把Service和切片信息变成内核规则。二者之间有通知和处理时间。控制面上已经出现新端点，A机完全可能还沿用旧规则。

有一个容易漏查的分组条件。假设滚动更新时旧版`http`指向8000，新版改成9000且程序也同步更改。一个切片里的端点共享同一组端口定义。两版都可以被同一个Service选中，却需要分到不同的[EndpointSlice](https://kubernetes.io/docs/concepts/services-networking/endpoint-slices/)里。查到第一份切片就停下，可能漏掉新版。

## 同一条TCP连接，四处抄数

用“客”代替客户端Pod地址，“服”代替Service虚拟地址，“推”代替推理Pod地址。客户端这次选的临时端口是41000。先跟建立连接的第一个SYN包走。此时连HTTP请求行都还没发出去。

**图3　目的地址在A机改写，H机按真实Pod地址交付**

```mermaid
flowchart TD
A["客户端向服的80端口连接"] -->|经过虚拟网卡| B["A机网桥与主机协议栈"]
B -->|进入路由前的规则| C["匹配Service地址和端口"]
C -->|选择端点并改写目的| D["目的变为推的8000端口"]
D -->|按新目的查路由| E["A机向H机转发"]
E -->|H机按Pod网段转发| F["H机网桥与虚拟网卡"]
F -->|送至沙箱| G["端口8000的监听套接字"]
```

|记录点|源|目的|这一步为什么成立|
|---|---|---|---|
|客户端发起连接|客，41000|服，80|普通DNS记录提供虚拟地址，应用选了端口|
|A机改写后发往H机|客，41000|推，8000|目的地址转换同时改了目的端口|
|H机回送握手响应|推，8000|客，41000|按收到的对端地址、端口返回|
|A机交回客户端|服，80|客，41000|反向转换恢复客户端认识的服务端身份|

在A机，首包从Pod进入主机，经过`PREROUTING`里的规则，转到`KUBE-SERVICES`及对应的服务链、端点链，最后执行目的地址转换（DNAT）。虚拟地址不用真的绑在某台推理Pod的网卡上。换成宿主机自身发起连接，起点要看`OUTPUT`。这一区别解释了为什么从节点测试和从客户端Pod测试可能得到不同结果。

Linux的连接跟踪（conntrack）按协议、两端地址及端口等信息识别连接，保存原方向和回复方向的关系。首次选好后端后，同一连接的后续包沿用这份转换。回包经过A机时，内核识别出它属于回复方向，于是把源从“推，8000”还原为“服，80”。可以把[连接跟踪查找](https://github.com/torvalds/linux/blob/v6.8/net/netfilter/nf_conntrack_core.c)里的`resolve_normal_ct`和[转换处理](https://github.com/torvalds/linux/blob/v6.8/net/netfilter/nf_nat_core.c)里的`nf_nat_packet`连起来读。

握手完成，客户端才发送`POST /v1/completions`。回复的每一段也沿着这条连接返回。八张H200协同计算不需要客户端开八条连接。A机这次只承担客户端流量，不能凭跨机传了HTTP数据便认定两台机器的GPU参与了同一次计算。

## 后端换了，为什么同事还能收到旧版答案

考虑一次独立的更新练习。假设此时A机也有足够空卡运行新副本。旧版留在H机，新版在A机。客户端保持一条长连接。下面各时刻从同一只教学时钟读取，两份后端都没有被强制断开。

**图4　同一时刻，旧连接和新连接分别依据什么**

```mermaid
flowchart TD
A["A机已经更新规则"] -->|复用尚存的连接| B["已有连接跟踪映射"]
A -->|新建另一条连接| C["按新规则选择端点"]
B -->|旧进程仍能响应| D["仍从H机收取答案"]
C -->|仅新版就绪| E["这次访问A机的新副本"]
```

|时刻|记录|此刻怎样判断|
|---|---|---|
|第0秒|只有H机就绪，客户端建立第一条连接|记住它选中了H机|
|第5秒|新版已就绪，旧版转为未就绪，切片已更新|A机的转发规则还要单独确认|
|第6秒|A机规则已更新，本例只剩新版就绪|此时新建的第二条连接应到新版|
|第7秒|第一条连接仍在接收旧版的流式响应|映射仍有效，单看这个现象不能说更新失败|

若两份都就绪且没有会话亲和或其他选路偏好，[iptables模式](https://kubernetes.io/docs/reference/networking/virtual-ips/)可以随机选择后端。看`writeServiceToEndpointRules`，两个可选端点时，第一项按二分之一概率命中，余下交给第二项。即使新建两条独立连接，也可能都去同一台。更不用说一条连接里连续读了几十次流式片段。

若旧进程先退出，原连接可能中断。新规则不会把已生成一半的回答和模型缓存搬过去。是否重试，还得看应用如何处理重复输出。退出阶段也要区分`ready`、`serving`与`terminating`。没有普通就绪端点时，[这版后端筛选代码](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/proxy/topology.go)还可能选取正在终止但仍能服务的端点。

## 集群外的用户怎么拿到这段回答

把客户端换成办公电脑，照抄`lesson:80`就能用吗？[第01节](01-kubectl与API请求.md)只提交了Deployment和Service。`lesson`是[集群内部的Service](https://kubernetes.io/docs/concepts/services-networking/service/#type-clusterip)。办公电脑通常既查不到这个短名，也没有到虚拟地址的路由。就算八张H200已经算出了第一次内部测试的答案，这份清单也没有申请外部入口、签发证书或授权调用方。

给这道题补一个明确条件。平台已有面向授权客户端的HTTPS入口，四层负载均衡器把TCP流量转发到A机上的NGINX网关Pod。网关位于另一命名空间，不申请GPU。平台已经配好证书、访问控制和下表的路由。外部域名`infer.example`只用作纸面示例。先让H机上的r1独自接流量。

**图5　外部用户和八卡Pod各自连接到谁**

```mermaid
flowchart TD
A["办公电脑发起请求"] -->|外部域名解析| B["入口地址的443端口"]
B -->|转发加密流量| C["A机网关终止TLS"]
C -->|鉴权与路由| D["网关连接服务的80端口"]
E["集群DNS"] -->|提供虚拟地址| D
D -->|内核选择端点| F["H机r1的8000端口"]
F -->|上游回复| G["网关读取补全事件流"]
G -->|外侧连接加密送回| H["办公电脑解析文字"]
```

站在网关旁边看两次查名。第一次是办公电脑查入口，外部DNS告诉它到哪里建立连接。第二次是网关查后端，集群DNS让它拿到`lesson.infra-lab`的虚拟地址。答案可以缓存，两次查询不必在同一次请求里先后发生。把网关当作图3中的客户端，就能沿用刚才推导过的地址改写和回包路径。

|网关要做什么|这次请求里的值|怎样知道它走对了|
|---|---|---|
|接收HTTPS|客户端访问`infer.example`的443端口|握手时客户端用SNI说明要访问的域名，并验证网关出示的证书是否可信、是否覆盖该域名|
|识别业务请求|解密后看到`POST /v1/completions`|网关核对调用权限、主机名和路径。客户端传入模型名`lesson`并打开`stream`|
|转给vLLM|向`lesson.infra-lab:80`发送`POST /v1/completions`|本次网关保留原路径。由Service转到8000端口的过程也不会更改HTTP路径|
|逐段送回|vLLM在上游连接写入事件流，网关从外侧连接送给用户|用户仍与443端口通信。按本例无额外地址伪装的条件，vLLM看到的TCP对端是网关Pod|

[终止TLS](https://nginx.org/en/docs/http/configuring_https_servers.html)表示网关持有这段加密会话的密钥，能读出HTTP内容。本例的内侧连接走HTTP，外侧的证书没有给它加密。若内侧也需要加密，要核对那一段另行建立的TLS连接和后端身份。客户端与网关、网关与后端分别维护连接状态。

**多一个前缀，怎么就出现了404？** 改一道题。平台把外部路径改为`/ai/v1/completions`，网关使用普通前缀`location /ai/`，没有别的改写。按[NGINX的路径替换规则](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_pass)，`proxy_pass`的上游地址后若带路径`/`，就把匹配到的`/ai/`替换成`/`，得到vLLM熟悉的`/v1/completions`。若上游地址后完全没有路径，就保留`/ai/v1/completions`。后者仍能建立到8000端口的连接，却可能由vLLM返回404。把网关的路由命中记录与后端收到的请求行对齐，才能分辨404出在哪一层。

如果平台使用[Kubernetes Gateway API](https://kubernetes.io/docs/concepts/services-networking/gateway/#request-flow)，可按这张表反查配置。`GatewayClass`指向负责实现它的控制器，`Gateway`描述监听入口，`HTTPRoute`把主机名和路径规则关联到后端。假设路由和`lesson`同属`infra-lab`，要核对路由能否挂到该监听器、`backendRefs`是否指向Service端口80、前缀是否按约定改写。某些实现直接从端点中选Pod，绕过了上图的虚拟地址转换。使用哪条路，要看网关实际采用的后端地址。

**换机追问**　A机腾出八张A100，r2已经就绪，H机r1仍在排空。此时只允许新建的上游连接去r2。办公电脑重新建立了HTTPS连接，收到的一定是r2的回答吗？

不一定。若网关启用了[上游连接复用](https://nginx.org/en/docs/http/ngx_http_upstream_module.html#keepalive)，恰好借到一条空闲但仍连着r1的连接，而且r1还允许接收请求，这次就可能继续访问H机。若网关新建上游连接，且所在节点的规则已经只选r2，才会走向A机。网关日志里的`$upstream_addr`在本例中可能只写着Service虚拟地址和80端口。还得凭同一请求在后端的记录，才能确认落在哪个Pod。

## 练习　同样的请求在两个命名空间结果不同

在已确认的练习集群中，可只读核对以下字段。没有集群就用上表。查询不打印地址。重点看选择器、命名目标端口、每份切片的实际端口和状态。命名空间里列出了策略，也要核实网络实现是否执行它们。

```bash
kubectl -n infra-lab get service lesson -o jsonpath='{.spec.selector.app}{" "}{.spec.ports[0].port}{" "}{.spec.ports[0].targetPort}{"\n"}'
kubectl -n infra-lab get endpointslices -l kubernetes.io/service-name=lesson -o jsonpath='{range .items[*]}{.ports[*].port}{" "}{.endpoints[*].conditions.ready}{"\n"}{end}'
kubectl -n infra-lab get networkpolicy -o jsonpath='{range .items[*]}{.spec.podSelector.matchLabels}{" "}{.spec.policyTypes}{"\n"}{end}'
```

**题目**　客户端迁到另一个命名空间。短名解析失败，改用`lesson.infra-lab`后查到了正确的虚拟地址，但新连接仍然超时。服务端在原命名空间内可以正常接收请求。能否认定是服务端入口策略拦住了它？

**答案**　还不能。第一处差异可以用DNS搜索域解释。新地址已经查对，就继续检查迁移后客户端的出站范围、后端允许的入站来源，以及客户端所在节点的实际路由与转发规则。若两侧都被隔离，需要两边分别允许。只有网桥和地址管理插件时，不能凭一份策略对象断言它生效了。按地址段匹配还要核对网络实现看到的是改写前还是改写后的地址，详见[NetworkPolicy的执行边界](https://kubernetes.io/docs/concepts/services-networking/network-policies/)。

接下来回到[探针与首段回答](09-探针与首段回答.md)。连接已经通了，为什么收到响应头以后，用户还要继续等？
