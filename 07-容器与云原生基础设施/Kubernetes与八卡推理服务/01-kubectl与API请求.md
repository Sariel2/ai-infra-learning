# 集群进阶01　只敲一次kubectl apply，为什么服务可能只建好一半？

一台服务器有八张A100，另一台有八张H200。现在要把上一卷的推理容器交给Kubernetes管理。你准备了一份清单，终端说Deployment已应用，下一行却说无权修改Service。几分钟后，同事看到八张H200已经在工作。此时他能通过服务名发请求吗？

先把这两个名字分开。Deployment描述“我要维持几份这样的程序”，Service描述“客户端如何找到符合条件的后端”。它们能写在同一份文件里，API服务器仍会分别处理。前一个对象被接受，后一个失败，不会触发整份文件自动回滚。若此前没有这项Service，运行起来的Pod也得不到这份清单所承诺的稳定访问入口。

## 把上节课的一条命令拆成两个对象

先看左边那条[Docker启动命令](../Docker与八卡推理容器/01-docker-run与设备申请.md)。它把设备、模型目录和端口交给一台已经选好的主机。这次先写条件，让控制器创建Pod、让调度器选机器，再让那台机器的kubelet准备资源。

|在单机上关心什么|这份清单怎样表达|由谁继续处理|
|---|---|---|
|在哪台机器运行|偏好带`accelerator=h200`标签的节点|调度器先判断能不能放，再比较可行节点|
|一次拿几张卡|容器申请8个`nvidia.com/gpu`单位|调度时按整卡资源计数，具体设备由节点侧安排|
|几张卡一起算|`--tensor-parallel-size=8`|vLLM在同一Pod内组织八个成员|
|从哪里读权重|已有的卷声明挂到`/weights`|节点和存储驱动准备可读目录|
|谁能访问服务|命名空间内用`lesson`的80端口，转到目标端口`http`|Service选后端，目标名在Pod里对应8000|
|进程起来后怎么接流量|先做启动探测，再做就绪探测|节点上报条件，端点与网络规则随后更新|

本卷按上游Kubernetes v1.34.0读代码，假设常规Linux集群、containerd和已配置的NVIDIA运行时。两机都能跑这份模型，整卡无切分、无共享。每次只要求一个Pod占用同一台机器的八张卡。A机已有别的任务申请4张，H机尚无GPU申请。CPU、内存和其余条件暂时都足够。这里没有把两台机器拼成十六卡模型。

下面的`lesson.yaml`用于离线阅读。镜像是占位名，假设其中已经装好vLLM v0.10.2。命名空间`infra-lab`与绑定好的共享模型卷声明`lesson-weights`已存在，存储允许两台机器同时只读挂载。先顺着`app: lesson`找匹配关系，再看`revision: r1`在哪里。若基础设施不同，请先保留这些差异，别把练习清单直接交给生产集群。

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: lesson
  namespace: infra-lab
spec:
  replicas: 1
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1
      maxUnavailable: 0
  selector:
    matchLabels:
      app: lesson
  template:
    metadata:
      labels:
        app: lesson
        revision: r1
    spec:
      automountServiceAccountToken: false
      affinity:
        nodeAffinity:
          preferredDuringSchedulingIgnoredDuringExecution:
            - weight: 80
              preference:
                matchExpressions:
                  - key: accelerator
                    operator: In
                    values: [h200]
      containers:
        - name: engine
          image: registry.example/ai/vllm:lesson-v1
          imagePullPolicy: IfNotPresent
          command: ["vllm", "serve", "/weights"]
          args:
            - "--served-model-name=lesson"
            - "--tensor-parallel-size=8"
            - "--max-model-len=4096"
            - "--port=8000"
          ports:
            - name: http
              containerPort: 8000
          resources:
            requests:
              cpu: "4"
              memory: 32Gi
              nvidia.com/gpu: 8
            limits:
              cpu: "4"
              memory: 32Gi
              nvidia.com/gpu: 8
          startupProbe:
            httpGet:
              path: /health
              port: http
            periodSeconds: 10
            timeoutSeconds: 3
            failureThreshold: 60
          readinessProbe:
            httpGet:
              path: /health
              port: http
            periodSeconds: 5
            timeoutSeconds: 3
            failureThreshold: 2
          volumeMounts:
            - name: model
              mountPath: /weights
              readOnly: true
            - name: shm
              mountPath: /dev/shm
      volumes:
        - name: model
          persistentVolumeClaim:
            claimName: lesson-weights
            readOnly: true
        - name: shm
          emptyDir:
            medium: Memory
            sizeLimit: 8Gi
---
apiVersion: v1
kind: Service
metadata:
  name: lesson
  namespace: infra-lab
spec:
  type: ClusterIP
  selector:
    app: lesson
  ports:
    - name: http
      port: 80
      targetPort: http
```

这里选`app`做稳定标签。发布时把模板内的`revision`改成`r2`，新老Pod仍能匹配同一个Service。若把Service的选择条件也固定成`revision: r1`，新Pod即使就绪，服务也不会把它当作符合条件的后端。还要保证同一命名空间里没有无关Pod误用这组标签。Service不会替你检查Pod由哪个Deployment创建。

**图1　文件里的两份声明怎样在Pod处相遇**

```mermaid
flowchart TD
A["lesson.yaml的两份文档"] -->|第一份| B["Deployment"]
A -->|第二份| C["Service"]
B -->|控制器按模板创建| D["ReplicaSet"]
D -->|维持一份| E["带有app标签的Pod"]
C -->|选择条件| F["查找匹配的Pod"]
E -->|标签与就绪条件| F
F -->|维护地址和端口| G["EndpointSlice"]
```

## 客户端究竟发了什么

以`kubectl apply --server-side --field-manager=infra-lesson -f lesson.yaml`为例。命令中的`--server-side`指定由API服务器合并期望配置。`--field-manager`给这次负责管理字段的工作流程起个名字，方便以后分清谁维护了哪个字段。这个字符串不能代替登录身份。

客户端读取当前上下文，选定API服务器和身份配置。接着读每段文档的`apiVersion`与`kind`。如何从单数的Deployment找到URL里的复数deployments？客户端通过服务发现得到资源映射，也可以复用已有缓存。映射还会告诉它这个资源是否归属于命名空间。清单已明确写出命名空间，因此路径中包含`infra-lab`。

|实际要提交的对象|方法|本例请求路径|
|---|---|---|
|Deployment|PATCH|`/apis/apps/v1/namespaces/infra-lab/deployments/lesson`|
|Service|PATCH|`/api/v1/namespaces/infra-lab/services/lesson`|

Service属于核心API组，走`/api`。Deployment属于`apps`组，走`/apis`。两者同名并不冲突。即使对象首次出现，服务器端应用也可以走PATCH，服务器再判断是创建还是合并。这里数的是针对这两个目标的申请，客户端另有可能查询资源发现、校验或兼容性信息。

打开[kubectl的apply实现](https://github.com/kubernetes/kubernetes/blob/v1.34.0/staging/src/k8s.io/kubectl/pkg/cmd/apply/apply.go)，从`applyOneObject`找`ApplyPatchType`与`helper.Patch`。再去[API服务器处理PATCH的代码](https://github.com/kubernetes/kubernetes/blob/v1.34.0/staging/src/k8s.io/apiserver/pkg/endpoints/handlers/patch.go)找apply分支。你会看到服务端需要旧对象和期望字段，不能简单把文件覆盖到磁盘上。

**图2　提交一个对象时，身份和配置分别在哪儿检查**

```mermaid
flowchart TD
A["API服务器收到请求"] -->|认证| B["确定调用者身份"]
B -->|授权| C["是否有权操作此资源"]
C -->|允许后| D["读取旧对象并处理申请"]
D -->|准备写入对象| E["准入与合法性检查"]
E -->|通过| F["提交持久化变更"]
E -->|拒绝| G["返回原因"]
F -->|写入成功| H["返回对象结果"]
```

这张图保留判断问题时有用的顺序，省略反序列化和交错进行的默认值、字段与版本处理。认证识别调用者，常见授权方式RBAC按身份、操作、资源和范围判断权限。准入还会检查最终要接纳的对象，某些准入逻辑可以先补字段，后续检查再决定是否接受。读请求不会因为能读取对象就自动拥有修改它的权限。细节可查[API访问流程](https://kubernetes.io/docs/concepts/security/controlling-access/)和[准入控制](https://kubernetes.io/docs/reference/access-authn-authz/admission-controllers/)。

## 明明允许PATCH，第一次发布怎么还会被拒绝

回到开头。假设调用者对两种资源都有`patch`权限，只有Deployment的`create`权限。此前两种对象都不存在。先猜一下，API Server会接受几份申请？

**图3　同一条请求，先看它要做什么，再看对象是否存在**

```mermaid
flowchart TD
A["收到服务端应用请求"] -->|检查patch权限| B["允许提交补丁"]
B -->|对象已存在| C["按更新处理"]
B -->|尚无此对象| D["按创建处理"]
D -->|还须有create权限| E["允许创建"]
D -->|缺创建权限| F["返回403"]
C -->|其余检查通过| G["更新成功返回200"]
E -->|其余检查通过| H["创建成功返回201"]
```

这是[PATCH处理函数](https://github.com/kubernetes/kubernetes/blob/v1.34.0/staging/src/k8s.io/apiserver/pkg/endpoints/handlers/patch.go#L200-L259)里容易漏读的分支。服务端应用允许从空对象起步合并。走到创建分支，API Server还要以同一调用者的身份检查`create`。沿着`createValidation`和`wasCreated`就能把权限和成功返回码对起来。图中只展示这几项判断，假设其余检查均通过。

下面是同一份清单两次提交的合成HTTP记录。第一次结束后，管理员只补齐了创建Service的权限。重试时仍然提交整份文件。

|申请|第一次|第二次|两轮结束后各有几份|
|---|---|---|---|
|Deployment lesson|201，创建了r1|200，合并到已有对象|同一份Deployment|
|Service lesson|403，缺创建权限|201，首次建成|一份Service|

四次PATCH只出现两次201。两个201各自确认创建了一个API对象。第二轮仍在同一个命名空间里找同一个名字，假设中途无人删掉重建，Deployment的`metadata.uid`也会相同。原封不动再交一次r1，Pod模板没变，不会仅因多发了一次请求就再启动一份八卡服务。

反过来，假如两份对象都已保存，随后却看到创建Pod被拒绝，**先看被拒的是谁发出的哪一条请求**。稍后是ReplicaSet控制器用自己的身份申请Pod。到[第03节](03-控制器与副本.md)再算一次，看看一台机器腾出八张卡之后，命名空间的[资源配额](https://kubernetes.io/docs/concepts/policy/resource-quotas/)为什么仍能挡住新版申请。

## 为什么同一个字段会有人抢着改

不带`--server-side`的常规`kubectl apply`默认走客户端应用。以已有对象为例，客户端对照上次应用注解、这次文件和线上对象计算补丁，首次创建另走创建请求。注解能帮它识别“上次我写过、这次我删了”的字段。[客户端应用说明](https://kubernetes.io/docs/tasks/manage-kubernetes-objects/declarative-config/)中有完整的合并例子。

本课采用[服务器端应用](https://kubernetes.io/docs/reference/using-api/server-side-apply/)。服务端通过`metadata.managedFields`等信息跟踪字段管理关系。假设练习流程申请一份副本，后来扩缩容流程把副本数改成2并取得该字段的管理权。此时再用原文件声明1，可能收到字段冲突。即使两个请求都由同一位管理员发出，字段的管理关系也值得单独看。

|观察到什么|当前能解释什么|下一步查哪一处|
|---|---|---|
|返回403，内容指出不允许patch|调用方缺少相应授权|核对资源、命名空间与操作，首次创建还需核对create权限|
|返回403，内容指向配额|请求走到准入检查后遭拒|找清被拒绝的对象种类与使用量，别只看状态码|
|返回409，内容指向字段管理冲突|另一个流程也在管理要改的值|确定副本数由谁维护，再决定是否从声明里交出这个字段|
|两个对象都被接受|两份期望状态已交给控制面|去找控制器处理这一代配置的记录|

如果把强制接管字段当成默认重试，下一轮扩缩容仍可能把值改回去。应该先约定管理边界。若由扩缩容流程负责，移交时还要核实有没有其他管理者继续持有字段及缺省行为，避免无意间先缩容。

## 在电脑上亲眼看到两条请求

本课提供[本机请求观察程序](实验/apply_probe.py)。有Python 3和已安装的kubectl时，在本卷的`实验`目录执行下面这行。只想读原理的读者可以直接看下表。程序从本章取出原样清单，只把它送到临时的本机模拟端。

```bash
python3 -B apply_probe.py
```

**图4　真实客户端接到一个只会回答练习问题的模拟端**

```mermaid
flowchart TD
A["读取本章清单"] -->|从标准输入传入| B["本机kubectl"]
C["临时配置和独立缓存"] -->|只指向回环地址| B
B -->|查询资源映射| D["模拟端列出两类资源"]
D -->|客户端选择路径| E["分别提交两次PATCH"]
E -->|检查请求类型和参数| F["记录对象种类与路径"]
F -->|返回练习结果| G["停止监听并清理临时文件"]
```

|观察项目|本机练习的预期结果|为什么要看它|
|---|---|---|
|请求体类型|`application/apply-patch+yaml`|区分服务器端应用和其他补丁|
|字段管理者|`fieldManager=infra-lesson`|读出本次声明使用的管理者名|
|试运行|两条请求都带`dryRun=All`|程序只接受明确的试运行请求|
|目标对象|先看到Deployment和Service各一条目标申请|这次没有直接向Pod资源路径发请求|

模拟端只实现练习需要的发现和回显，输入为这版客户端发送的JSON编码，JSON也是YAML可以表达的数据。程序显式指定临时配置、目标地址和工作目录，不读取当前集群凭据。为适配这个精简模拟端，实验关闭字段校验。它没有运行真实API服务器的鉴权、准入、etcd、调度器或GPU任务，不能给清单签发集群验收结论。

还要区分两种试运行。`--dry-run=client`不向服务器提交对象写入，但仍可能做发现查询。`--dry-run=server`会把请求交给指定的服务器，真实集群仍会检查权限并执行适用的校验。能避免访问现有集群，靠的是临时配置与显式本机地址。参见[API试运行语义](https://kubernetes.io/docs/reference/using-api/api-concepts/#dry-run)。

**练习**　第一份对象已应用，第二份因权限不足失败。随后只补齐了Service。原来H机上的八个工作进程需要重新加载模型吗？

**答案**　单独补建匹配的Service不会改变Pod模板，通常无需重建工作进程。应当检查现有Pod是否符合标签、就绪条件和目标端口要求。若它们已就绪，端点和网络规则更新后即可接收新连接。下一节去看[对象究竟怎样保存，控制器又怎样知道它变了](02-etcd与状态变更.md)。
