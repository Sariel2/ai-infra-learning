# 从Python到算子分派，谁来执行model(x)

你给线性层的`forward`打了断点。它只执行一行就返回了。把CPU上的运行记录展开，会看到`linear`、`t`、`addmm`。再看预测张量的求导历史，最先看到的却是`AddmmBackward0`。同一次预测，为什么看到了四个不同的名字？

先把问题缩到一个进程。PyTorch 2.9.1，普通稠密FP32张量，即时执行，保留梯度记录，关闭自动混合精度，不启用编译、追踪和自定义张量子类。沿用第7章的四行数据，按顺序重复16遍，输入和标签都不求梯度。只有`nn.Linear(1, 1)`的权重和偏置需要训练。先用CPU跟完整批64条的调用，最后再换到A100和H200。

### 为什么在模型名字后面加一对括号就能运行

先做个小实验。给模块装一个前向钩子。它是一段注册给模块的函数，每次模块正常完成前向调用后，帮我们记下输出形状。我们让同一个模块算两次，看记录本里有几行。

```python
import torch

model = torch.nn.Linear(1, 1)
with torch.no_grad():
    model.weight.zero_()
    model.bias.zero_()
x = torch.tensor([-1., 0., 0., 1.]).repeat(16).reshape(64, 1)
seen = []

def record(module, inputs, output):
    seen.append(tuple(output.shape))

handle = model.register_forward_hook(record)
a = model(x)
b = model.forward(x)
handle.remove()
print(seen, torch.equal(a, b))
print(x.requires_grad, a.requires_grad, b.requires_grad)
with torch.no_grad():
    print(model(x).grad_fn)
```

第一行输出`[(64, 1)] True`。两次预测数值相同，钩子只记到一次。第二行是`False True True`。直接调用前向方法绕过了这一层的模块钩子，里面用到的参数依旧参与自动求导。最后在`no_grad`里调用一次，预测的`grad_fn`才变成`None`。这三个开关可以分别验证，换成`model.eval()`也不会自动关掉求导。

|到哪个入口看|本例里做了什么|排查时该问什么|
|---|---|---|
|`model(x)`|Python通过模块类型的`__call__`处理调用|是否走了模块调用入口|
|`_wrapped_call_impl`|没有编译后的调用实现，进入`_call_impl`|是否真的在看即时执行|
|`_call_impl`|有钩子时按次序处理，平时没有钩子可以直接调用前向方法|观察点放在哪个模块上|
|`Linear.forward`|把输入、权重、偏置交给`F.linear`|传入的形状和参数是否正确|

可以同时打开[模块的调用分支](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/nn/modules/module.py#L1771-L1786)和[线性层的前向方法](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/nn/modules/linear.py#L134)。后者写得如此短，是因为权重和偏置已经作为模块的参数保存好了。`F.linear`也能独立使用，这时谁持有参数、谁把它们交给优化器，就要由调用者安排。调试时直接改成`model.forward(x)`，有可能恰好漏掉你想观察的那段处理。

### Python函数在哪里变成了张量算子

继续点进[函数式接口](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/nn/functional.py#L2302-L2304)，会看到`torch._C._nn.linear`。`_C`是编译好的扩展模块。在这里继续找一个写着两层循环的Python函数，已经找错了地方。许多这样的入口由构建工具根据声明生成。看[生成器对神经网络接口的归类](https://github.com/pytorch/pytorch/blob/v2.9.1/tools/autograd/gen_python_functions.py#L235-L236)，再去[原生算子声明](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/native_functions.yaml#L3360-L3365)搜索`linear(`，就能把`python_module: nn`和刚才的`_nn`对应起来。

ATen是PyTorch实现张量运算的核心C++库。绑定层负责把Python传来的对象和参数整理成底层接口能接收的形式。以普通张量为例，传入一个张量时可以借助已有的底层张量句柄。跨一次语言边界无需把64行数字读回Python，也无需把显存里的权重先复制到主机。下一件事才是找到符合这次请求的实现。

![算子定义、按键注册的实现和通用后备处理](https://blog.ezyang.com/img/pytorch-dispatcher/slide-12.png)

Edward Z. Yang，PyTorch分派器讲义原图 · 算子定义、按键注册的实现和通用后备处理　[看原图](https://blog.ezyang.com/img/pytorch-dispatcher/slide-12.png) · [出处](https://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/)

读图从上往下看。上面一段给取负运算`neg`登记名字、参数和返回值，中间一段说CPU遇到它时可以调用哪个函数，下面一段展示某类处理怎样给许多算子共用一个后备入口。后备处理可以做记录再转交，不能把它理解成任何算子在GPU失败后都会自动转到CPU。图里拿取负做示范，下面我们把同样的三个问题问一遍`linear`。

|声明里的一段|它规定了什么|它没有规定什么|
|---|---|---|
|`aten::linear`|命名空间和算子名字|实现是否只做一次计算|
|`Tensor input, Tensor weight`|两个必需的张量参数|二者在哪张卡、矩阵维度是否相容|
|`Tensor? bias=None`|第三个参数可为空，默认不传偏置|传了偏置后具体走哪条计算分支|
|`-> Tensor`|返回一个张量|结果形状和求导历史|

这份接口约定叫schema。比如把最后一维为2的输入送给只接收1个特征的线性层，参数类型完全可以符合声明，里面做矩阵乘法时依然会发现尺寸不匹配。遇到这种错误，优先对照[线性层的输入输出约定](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html)核对维度，来回更换CUDA版本没有解决形状问题。

### 每个算子有自己的分派表

想象给`linear`和`addmm`分别准备一本登记册。查找时先确定算子与重载，再根据输入和当前线程的状态选出一项。这个选择过程叫分派。它能解释一个看似奇怪的现象，同一个CPU张量先传给`linear`，再传给`addmm`，两次选中的处理方式可以完全不同。

![用分派键在单个算子的表中查找处理函数](https://blog.ezyang.com/img/pytorch-dispatcher/slide-06.png)

Edward Z. Yang，PyTorch分派器讲义原图 · 用分派键在单个算子的表中查找处理函数　[看原图](https://blog.ezyang.com/img/pytorch-dispatcher/slide-06.png) · [出处](https://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/)

看左边指向表格的箭头。一次查找会选中一项，右侧黑点表示可以去调用的函数。上面列着求导、追踪之类的处理，下面列着设备相关的处理。别沿着表格从上往下念成时间顺序。一眼看不到的关键是，某项处理完自己的部分后，还可以把后续工作再交还给分派器。

在本机可以直接查看。下面带下划线的接口用于排查内部行为，输出会随版本、构建选项而变。这里仅打印CPU有关的注册类别，避免把编译时的文件路径也带出来。

```python
import torch

x = torch.tensor([-1., 0., 0., 1.]).repeat(16).reshape(64, 1)
print(torch.ops.aten.linear.default._schema)
print(x.requires_grad, torch._C._dispatch_keys(x))
for name in ("aten::linear", "aten::addmm"):
    print(name)
    for row in torch._C._dispatch_dump_table(name).splitlines():
        if row.startswith(("CPU:", "AutogradCPU:")):
            print(row.split(":")[0], row.rsplit("[", 1)[-1].rstrip("]"))
```

|这次CPU实验查到的行|`aten::linear`|`aten::addmm`|
|---|---|---|
|CPU|`math kernel`|`kernel`|
|AutogradCPU|`math kernel`|`autograd kernel`|

这里的kernel泛指在该项下执行工作的函数。CPU上也能打印出这个词。`linear`两行都指向可由已有运算表达的数学实现，`addmm`把设备计算与自动求导的处理分开登记。注册表能告诉我们某项对应什么程序。要确认这一次真走了哪条路径，还得结合输入和运行记录。

### 为什么x不求梯度，身上还有AutogradCPU

上个实验同时打印了`False`和含有`AutogradCPU`的键集合。键可以理解为参与分派的标记。一个张量带有处理某类工作的能力，和这次运算是否真的需要为它计算梯度，是两件可以分别检查的事。何况输入还有权重和偏置，分派器也得看它们。

![合并张量和线程状态中的键，再排除已处理的键](https://blog.ezyang.com/img/pytorch-dispatcher/slide-07.png)

Edward Z. Yang，PyTorch分派器讲义原图 · 合并张量和线程状态中的键，再排除已处理的键　[看原图](https://blog.ezyang.com/img/pytorch-dispatcher/slide-07.png) · [出处](https://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/)

先看原图里几个有色的横条。每条表示一组开关，相同位置的开关只要有一个打开，合并后就保留。再看下方被去掉的部分，已处理过或临时禁用的类别可以排除。图作于2020年，作者在原文里补充过一处变化，图中把Autograd放在全局集合的画法已经过时。现在普通张量自身就携带相关键。图中拿CPU和CUDA两种颜色解释合并，也没有承诺两个设备上的矩阵能直接相乘。

|按本例追一次|要看什么|常见误判|
|---|---|---|
|合并输入|输入、权重、偏置都能贡献键|只看第一个参数|
|合并线程状态|当前线程可以额外开启或排除某些处理|张量带有自动混合精度的键就一定会降精度|
|略过空处理|对这个算子只表示继续往下走的项可以跳过|所有键都要各执行一次|
|按优先级查表|选出本轮调用的入口|从注册表就能读出实际耗时|

源码里可以先看[合并和排除的运算](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/core/dispatch/DispatchKeyExtractor.h#L17-L49)，再看[按算子过滤的地方](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/core/dispatch/DispatchKeyExtractor.h#L185-L198)。线程状态只作用于当前执行上下文。不同线程里用同一个模型观察到不同精度，值得先查每个线程是否都进入了预期的自动混合精度上下文。

以`addmm`为例，自动求导的处理要判断本次是否需要建立反向连接，决定为反向保留什么，再让设备实现把数值算出来。如果再次从头选，可能又选中自己。为此，处理函数可以交给分派器一组已经去掉本层处理的键，这叫重新分派。对比[首次调用](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/core/dispatch/Dispatcher.h#L777-L789)和[重新分派](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/core/dispatch/Dispatcher.h#L834-L849)，后者直接使用传入的集合。这样，前向计算期间就能安排好反向需要的信息，真正沿连接计算梯度要等到`backward()`。

### 找到本例真正走的分支

回到原生声明，`linear`登记在`CompositeImplicitAutograd`下面。把这个长名字分开理解。组合实现能继续调用其他张量算子，自动求导可以沿这些内部运算建立反向路径。因此预测结果未必带着一个叫LinearBackward的节点。某些特殊设备或布局还有单独登记的实现，这里沿着普通CPU和CUDA稠密输入来读。

打开[Linear.cpp里选择计算方式的代码](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/Linear.cpp#L68-L115)。先排除特殊布局和移动端分支，然后检查输入是不是二维、偏置是否存在。本例两个条件都满足，得到`at::addmm(*bias, input, weight.t())`。如果重新创建层时写了`bias=False`，同一份普通二维输入会走到下面的`matmul`。比较两份运行记录前，先确认模型配置相同。

|传到`addmm`的参数|本例形状|怎样参与计算|
|---|---|---|
|`self`即偏置|[1]|按输出形状广播，每一行都加上b|
|`mat1`即输入|[64, 1]|第i行给出该作业的x|
|`mat2`即转置后的权重|[1, 1]|把输入特征映射为预测值|
|输出|[64, 1]|每行得到一个运行秒数估计|

[addmm的定义](https://docs.pytorch.org/docs/2.9/generated/torch.addmm.html)允许给偏置和矩阵积分别乘上系数，默认均为1。这里权重只有一格，转置前后看不出变化。试想每个作业提取3个特征，预测2个量。层里的权重形状会是[2, 3]，每行对应一个输出。要让[64, 3]乘上它，右边必须改读成[3, 2]。上一节的步长就在这里派上用场，转置可以先给出视图，具体计算库如何读它要继续往下查。

看[addmm和带输出参数的变体](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/native_functions.yaml#L7095-L7120)，普通版本通过`structured_delegate`复用`addmm.out`的结构化实现。这样可以共享输出准备和设备计算的逻辑。对照其中的CPU与CUDA两行，可以分别找到`addmm_out_cpu`和`addmm_out_cuda`。调用者用的依旧是返回新结果的接口，无需手动传入`out=`。

### 用运行记录对照推导

```python
import torch

x = torch.tensor([-1., 0., 0., 1.]).repeat(16).reshape(64, 1)
y = 2*x + 4
model = torch.nn.Linear(1, 1)
with torch.no_grad():
    model.weight.zero_()
    model.bias.zero_()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
    p = model(x)
    loss = (p - y).square().mean() / 2
keep = {"aten::linear", "aten::t", "aten::addmm", "aten::sub",
        "aten::square", "aten::mean", "aten::div"}
print([e.name for e in trace.events() if e.name in keep])
print(type(p.grad_fn).__name__, loss.item())
loss.backward()
print(model.weight.grad.item(), model.bias.grad.item())
```

在2.9.1的CPU环境中，筛选后依次读到`linear`、`t`、`addmm`、`sub`、`square`、`mean`、`div`。这里特意只保留了七种名字。前三项有嵌套关系，父算子的总时间可能已经包含子算子的时间，不能直接把三项总时间加起来。预测张量显示`AddmmBackward0`，初始损失9，两个参数的梯度分别为−1和−4。

最后一个数字可以反过来验证分派过程。对每行预测的导数是`(pᵢ−yᵢ)/64`，64行都加过同一个偏置，所以反向时必须把这64个贡献加回那一个位置，合计−4。再乘上各行的输入求和，就得到权重梯度−1。对照[addmm的求导定义](https://github.com/pytorch/pytorch/blob/v2.9.1/tools/autograd/derivatives.yaml#L256-L262)，还能看出为什么输入自身不求梯度，反向算权重时仍然要用到它。若随后让学习率0.5的普通SGD更新一次，权重变为0.5，偏置变为2。

### 切换到八卡或十六卡，哪一步会改变

|数据并行配置|一个进程交给线性层的输入|要核实的事|
|---|---|---|
|单进程CPU对照|[64, 1]|先核对形状、损失与梯度|
|一台八卡A100或一台八卡H200|[8, 1]|各进程的输入、标签、参数放在各自的同一张卡|
|两机十六卡|[4, 1]|各进程都计算本地预测，由分布式训练层协调梯度同步|

这里按顺序等分，每份都含完整的四行循环，所以各进程恰好能算出相同的局部梯度。就算漏掉同步，初始结果也可能看起来正确。验证多卡时还得换一种切分，让各进程先看到不同的数据，再对照同步后的梯度。分派器选择本进程里的实现，不负责给十六张卡分样本。

两种卡都可能选到CUDA实现，表中出现相同的名字，也无法保证最后运行相同的GPU程序。一次`addmm`是否需要额外准备偏置，`square`和`mean`各自怎样读写显存，真正向GPU提交了多少次工作，都要继续看设备端实现和时间线。这正是下一节要接着追的部分。
