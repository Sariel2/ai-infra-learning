# 第08章　同一条推理请求，从80端口到8000端口

在`infra-lab`里已有两个`inference`副本。让同一命名空间里的客户端把数字3发给`inference`的80端口，程序在8000端口收到了请求，回了7。再把其中一个Pod换掉，它的地址变了。客户端连配置都没改，过一会儿还能收到7。这里沿用第07章的清单，没挂第03章的外部系数文件，程序用默认系数2。

假设这是一个使用普通ClusterIP服务的Linux集群，没有额外的应用层代理。把一次调用拆成两个时间来看。先看请求发出前，节点已经知道了什么。再跟着发出的数据走一趟。

## 一条请求还没发，哪些信息已经准备好了

在[第07章的Deployment](07-工作负载与配置.md)旁边放这份Service。Service给一组会更换地址的Pod提供稳定的访问入口。这里的稳定指这个Service存续期间，删除再建可能分到别的地址。下面的YAML用于读图和离线练习，没有在服务器上创建对象。

```yaml
apiVersion: v1
kind: Service
metadata:
  name: inference
  namespace: infra-lab
spec:
  type: ClusterIP
  selector:
    app: inference
  ports:
    - name: api
      protocol: TCP
      port: 80
      targetPort: http
```

新手最容易漏读最后一行。这里用了两个端口名，`api`是Service这侧给端口取的名字。`http`要回到匹配的Pod里找，那里声明了`name: http`和`containerPort: 8000`。用名字作目标，后来即使调整某一版容器的端口号，只要名字和实际监听端口仍能对上，客户端仍可使用80。[Service端口规则](https://kubernetes.io/docs/concepts/services-networking/service/)允许这两侧分别命名。

**图1　控制面把后端变化交给节点**

```mermaid
flowchart TD
A["Service选择条件"] -->|选哪些| C["端点切片控制器"]
B["Pod标签和就绪状态"] -->|谁能接流量| C
C -->|维护| D["EndpointSlice"]
D -->|监听变化| E["节点转发规则"]
```

EndpointSlice把后端地址分批记录下来。对这里带选择器的Service，控制器在同一命名空间找`app: inference`的Pod，解析目标端口，把后端地址、端口和状态写入端点切片。节点上的kube-proxy或其他实现同时观察Service和EndpointSlice，更新转发规则。图里省略了它直接读取Service的那条线。

假设甲在A机，乙在H机。现有一份切片同时列着两个地址，能不能据此认定两边都在接流量？

|地址对应的Pod|端口|就绪条件|下一条新连接|
|---|---|---|---|
|甲|8000|`ready=true`|本例中可选|
|乙|8000|`ready=false`|先排除，检查乙的就绪探针|
|替换乙的新Pod|8000|从假变真|等端点和转发规则更新后才有机会接到|

前两行描述同一时刻，第三行描述之后的替换。这里只考虑普通Service、非终止Pod和默认集群内流量策略。排查退出中的长请求时，还得看[端点条件](https://kubernetes.io/docs/concepts/services-networking/endpoint-slices/)里的`terminating`和`serving`。一个后端可以已进入退出流程，仍在完成手头的请求。把它从新连接的选择范围移走，不能把旧连接里已生成的一半回答转给别的副本。

## 这次真正走网络的是什么

客户端先把名字交给解析器。集群常用CoreDNS提供域名解析，Pod内的搜索域让同一命名空间的客户端可以用短名`inference`。换到另一个命名空间，先试带命名空间的`inference.infra-lab`。如果客户端所在的命名空间恰好也有一个同名Service，短名甚至可能解析成功，却连到另一个应用。[集群DNS规则](https://kubernetes.io/docs/concepts/services-networking/dns-pod-service/)给出了搜索域的具体展开方式。

普通Service的地址记录通常指向它的虚拟IP，也叫ClusterIP。无头Service使用`clusterIP: None`，按后端发布地址，客户端要能处理多个地址和地址变化。照着普通Service的思路去找无头Service的虚拟IP，会找不到。

**图2　客户端在A机，选中的后端在H机**

```mermaid
flowchart TD
A["客户端查服务名"] -->|解析| B["得到服务虚拟IP"]
B -->|连接80端口| C["A机转发规则"]
C -->|选中乙| D["乙的地址和8000端口"]
D -->|跨机到达| E["H机上的乙进程"]
E -->|计算| F["响应内容为7"]
```

以Linux上kube-proxy的iptables模式为例。连接的第一个包带着虚拟IP和80端口出发，遇到事先写好的规则。规则选定乙，把目的地址和端口改成乙的地址和8000端口。这个动作叫目的地址转换，常写作DNAT。包再按到乙的路由送出去。kube-proxy平时维护规则，业务数据由内核处理。

回复时，连接跟踪保存的映射能让内核做反向转换。客户端仍然认为自己在和Service的80端口通信。这里最值得记住的是选择发生的时机。

回头做[第06章的快照丁](06-Kubernetes控制面.md)。那道纸面题假设服务支持长连接，并能标出副本名。第03章的小程序用标准库默认的HTTP/1.0响应，未开启持久连接，也没有把副本名写进响应。用它能检验端口和算式，不能直接重现快照丁。

换成支持长连接、能区分副本来源的服务，假设客户端复用一条TCP连接连续提交20次HTTP请求，这20次可能全到乙。即使后来加了第三个副本，原连接也不会自动平均拆开。做负载对照时应另外记录新建连接数、每条连接承载的请求数和每个后端实际处理的数量。哪怕每次都新建连接，也不能要求20次恰好一边10次。

[虚拟IP和代理模式](https://kubernetes.io/docs/reference/networking/virtual-ips/)还有其他实现。拿到一台新机器，先查明谁处理Service转发，再决定该到哪里看规则。

## 从A机到H机还有一段路

上面的目的地址已经换好了。A机怎么知道乙的地址在另一台机器上？

先回到乙刚创建时。容器运行时为Pod准备网络环境。在常见Linux实现中，它按[CNI接口](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/network-plugins/)调用插件，建立Pod的网络连接、配置地址和路由。以一对虚拟网卡为例，一端在Pod里，另一端在宿主机。把数据交到一端，另一端就能收到。至于怎么跨过两台宿主机中间的网络，要看集群选的网络方案。

**图3　同一个Pod包，两种跨机走法**

```mermaid
flowchart TD
A["A机查去往乙的路由"] -->|直接路由| B["按Pod目的地址转发"]
A -->|隧道封装| C["外层写H机地址"]
B -->|路由可达| D["H机收到Pod包"]
C -->|H机解封| D
D -->|送入| E["乙的网络接口"]
```

走直接路由时，沿途要能把去往乙所在地址段的包送到正确节点。走隧道时，把原包再装进一个外层包，底层网络只要能把外层送到H机。外层头也占空间。若只有跨机的大响应卡住，小请求一直成功，最大传输单元及路径上的分片、丢包值得查，但要先排除应用超时，单凭一次大请求失败还定不了原因。

|在集群里看到了什么|先核实哪件事|这次排障有什么不同|
|---|---|---|
|[Calico](https://docs.tigera.io/calico/latest/reference/architecture/overview)|是否由它管理Pod路由，还是只做策略。节点上的Felix负责写入哪些规则|查节点路由和策略，再看实际启用的跨机方式。看到Calico就认定使用BGP容易查错地方|
|[Cilium](https://docs.cilium.io/en/stable/network/kubernetes/kubeproxy-free/)|是否启用了基于eBPF的kube-proxy替代。eBPF允许程序在内核特定位置处理连接和数据包|启用套接字层负载均衡时，进程发起连接时就可能已经选到后端。查不到传统的Service转发链也可能正常|
|[NetworkPolicy](https://kubernetes.io/docs/concepts/services-networking/network-policies/)|网络实现是否执行策略，客户端出口和后端入口分别有没有被隔离|两侧都受限时要同时放行。若查名字就失败，先核对客户端到DNS的路径|

两个Pod的HTTP请求能跨机，仍不能说明训练通信使用了RDMA。这里测到的只是这条TCP路径。训练时把[K17的网卡和通信记录](../02-知识点/K17.md)单独留一份。

## 一个容易误导人的成功结果

在本机做`kubectl port-forward service/inference 8080:80`，如果能拿到7，能否判定集群Service正常？[端口转发](https://kubernetes.io/docs/reference/kubectl/generated/kubectl_port-forward/)会选中一个Pod，把本地端口转到它对应的目标端口。它绕开了原客户端的DNS查询和正常访问虚拟IP的路径。这个结果只能缩小问题范围。

若已有获准使用的练习集群，可以先在管理终端核对以下只读信息，确认第一条显示的环境正确后再继续。没有环境就用图1的端点表代替。

```bash
kubectl config current-context
kubectl -n infra-lab get service inference -o yaml
kubectl -n infra-lab get pods -l app=inference --show-labels -o wide
kubectl -n infra-lab get endpointslices -l kubernetes.io/service-name=inference -o yaml
```

再从同一命名空间内已有、获准测试的Python客户端运行小程序。前提是服务确实指向第03章的教学程序，别往真实推理服务发送这条样本。本例只建立一条连接，预期状态码200，内容为7。

```python
import http.client

client = http.client.HTTPConnection("inference", 80, timeout=5)
try:
    client.request("POST", "/predict", body=b"3",
                   headers={"Content-Type": "text/plain"})
    response = client.getresponse()
    print(response.status, response.read().decode().strip())
finally:
    client.close()
```

现在把客户端的结果与前面查到的对象配对。假设每轮只有表中这一处变化，先遮住最后一列，说说下一步该到哪儿查。三轮测试都可能观察到Pod里进程正常，最终处理方式却不一样。

|客户端看到的现象|另一条线索|下一步|
|---|---|---|
|短名查不到地址|客户端从`infra-lab`移到了另一个命名空间|换带命名空间的名字复查。若仍失败，再查DNS配置和出站策略|
|能解析，连接未成功|两个Pod都就绪，切片里却没有后端地址|逐字比较Service的选择器和实际Pod标签，再查命名端口有没有匹配|
|能解析，后端地址也对，连接被拒绝|切片写着80，程序监听8000|查Service是不是漏写了`targetPort`。没有它时目标默认沿用Service端口|

第三轮最费解的是，Pod的就绪探针甚至还会成功。沿第07章的清单读一遍，探针直接用Pod上叫`http`的端口探测应用，绕过了写错的Service。两条证据可以同时成立。

如果集群内能得到7，集群外访问同一路径却得到404，先对照外部请求的主机名和路径。[Ingress](https://kubernetes.io/docs/concepts/services-networking/ingress/)描述外部HTTP路由规则，必须有相应的控制器实现。这里的规则应把请求交给`inference`的Service端口80，还要核实路径有没有被改写。有些实现会直接选择后端Pod。通过网关日志查请求有没有到达应用，才能区分网关没匹配到规则和应用自己返回404。
