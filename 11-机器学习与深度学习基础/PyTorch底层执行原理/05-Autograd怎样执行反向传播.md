# Autograd怎样执行反向传播，谁在等最后一份梯度

执行`loss.backward()`之前，把预测结果留给两个不同的打分函数。一个关心预测时间差了多少秒，另一个想让所有预测整体偏小一点。两条路都会改变同一份权重。先算完的那条能不能直接改参数？另一条迟到时，程序怎么知道该把它加到哪里？

先把第二条路拿掉，认清一个损失怎样把梯度送到参数。再加回第二条，找出负责等待和相加的地方。最后故意在反向开始前改掉一份数据，看引擎能发现哪些错误。

## 前向运行时，PyTorch已经在准备反向

沿用预测作业耗时的小模型。每行一个特征x，目标秒数y。四行`x = [−1, 0, 0, 1]`按顺序重复16遍，整理成64行1列，`y = 2x + 4`。权重w和偏置b从0开始，输入和目标不求导。下面按PyTorch 2.9.1普通即时执行模式讲，先在CPU上复算。

![输入、权重、偏置和损失之间的依赖](https://docs.pytorch.org/tutorials/_images/comp-graph.png)

PyTorch自动求导入门原图 · 输入、权重、偏置和损失之间的依赖　[看原图](https://docs.pytorch.org/tutorials/_images/comp-graph.png) · [出处](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)

从图左到右读。x与w相乘，加b得到z。虚线框内是会学习的参数。图右的CE用分类目标y计算交叉熵。我们保留左边的线性变换，把右边改成适合预测秒数的半均方误差。只换这几步，前向的结果和反向需要的中间值都会改变。

```python
import torch
from torch import nn

x = torch.tensor([-1., 0., 0., 1.]).repeat(16).reshape(64, 1)
y = 2 * x + 4
model = nn.Linear(1, 1)
with torch.no_grad():
    model.weight.zero_()
    model.bias.zero_()

p = model(x)
r = p - y
loss = r.square().mean() / 2
for t in (x, model.weight, p, r, loss):
    print(tuple(t.shape), t.requires_grad, t.is_leaf,
          type(t.grad_fn).__name__)
```

把后面的Python代码按顺序接在这一段后面。先关注最后三列。`requires_grad`表示是否需要对这个张量跟踪梯度。`is_leaf`帮助区分从外部给出的参数与由可求导操作产生的结果。`grad_fn`指向生成这个结果所对应的反向节点。x也被归为叶子，但不要求导。看见叶子标志，还要检查它是否真的要求梯度。

|张量|需要梯度|叶子|此例的grad_fn|要留意什么|
|---|---|---|---|---|
|x|否|是|空|算权重梯度时仍然要读取x|
|weight|是|是|空|由优化器管理，梯度最终累加到这里|
|p|是|否|AddmmBackward0|需要把误差信号拆给偏置和权重|
|r|是|否|SubBackward0|预测与目标相减|
|loss|是|否|DivBackward0|求导从标量损失开始|

普通前向中，启用梯度记录且某个可微输入需要梯度时，相关运算会留下反向节点。分支由本轮Python实际走过的路径决定。假如偶数步额外做一次平方，奇数步跳过，反向图也会不同。下一轮前向会建立新的运算关系，模型参数则可以反复使用。

## 从一个节点走到下一条边

把节点Node想成一段要执行的反向计算。它接收损失对本操作输出的梯度，结合前向留下的必要信息，算出损失对各个输入的梯度。比如r平方的局部导数是2r，传进来的数是g，就送出`2r × g`。这种沿计算链反复传递的办法，避免为每一层显式建立所有输入和输出两两之间的导数矩阵。

边Edge要说清两件事。下一次找哪个节点，还要把结果交给它的第几个输入槽。设前向某一步产生两个输出，后续都参与了损失，反向要分清一个梯度属于第一个输出，另一个属于第二个输出。若同一输出被多处使用，各条路送来的贡献会落在同一槽里相加。源码里的[Edge定义](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/csrc/autograd/edge.h)把这两个信息记成`function`和`input_nr`。

```python
def walk(node, seen):
    if node is None or node in seen:
        return
    seen.add(node)
    edges = node.next_functions
    print(type(node).__name__,
          [(type(n).__name__, slot) for n, slot in edges])
    for n, _ in edges:
        walk(n, seen)

walk(loss.grad_fn, set())
```

这段只是查看相连的节点，并不驱动反向。顺着本机2.9.1的输出，用下表把实际数字代进去。这里64项残差的平方和是1152，平均18，除以2得到9。标量`loss.backward()`的起点是损失对自身的导数1。若改为对整列p求导，要给出形状匹配的起始梯度，告诉引擎各行各占多大权重。

|反向节点|收到什么|送给谁|
|---|---|---|
|DivBackward0|标量1|除以2，向均值节点送0.5|
|MeanBackward0|标量0.5|分给64行，每行1/128|
|PowBackward0|每行1/128|乘2r，得到每行r/64|
|SubBackward0|每行r/64|原样传给预测，目标不求导|
|AddmmBackward0|一列预测梯度|按行求和给偏置，用输入和这列梯度计算转置权重的梯度|
|TBackward0|对转置结果的梯度|转回原权重的布局|
|AccumulateGrad|叶子参数各自收到的梯度|更新相应参数的.grad缓冲|

看到`AddmmBackward0`的三条记录，其中一条是`NoneType`，它对应无需梯度的输入x。模型正向用了权重的转置，因而梯度还要走过`TBackward0`。本例矩阵只有1行1列，转置前后数值一样，换成多输入多输出就不能忽略这一步。节点名字会随运算实现和后端变化，检查时以参数归属与梯度数值为准。

### 把一个非标量输出的起始权重算明白

假设只关心第一项和最后一项作业，把p首尾两个预测相加，其他行不计。可以给p传入一列64个起始权重，首尾为1，其余为0。两个输入分别为−1和1，斜率梯度相加为0，偏置贡献却是1加1，合计2。把这两个权重换成0.5，偏置梯度就变成1。这里没有用y，也没经过平方损失，不能拿这个结果去对照训练时的−4。

换回损失，偏置梯度是所有残差的平均值−4，斜率梯度则是所有`x × r`的平均值。算出−1和−4后，学习率0.5的SGD若执行一次更新，w会变成0.5，b会变成2。下面为了让两次反向可比较，故意不执行这一步。

## 共享结果被用两次，谁来等

![前向保留的数值怎样交给反向节点](https://raw.githubusercontent.com/pytorch/pytorch.github.io/master/assets/images/augmented_computational_graph.png)

PyTorch计算图构造原图 · 前向保留的数值怎样交给反向节点　[看原图](https://raw.githubusercontent.com/pytorch/pytorch.github.io/master/assets/images/augmented_computational_graph.png) · [出处](https://pytorch.org/blog/computational-graphs-constructed-in-pytorch/)

图左蓝色是前向。先把两个输入相乘得到a，取对数得到y1，另一支对第二个输入取正弦得到y2。两支相乘后继续往上。右边绿色按反方向工作。看从蓝色区域伸向右边的线，乘法反向需要另一因子的值，求对数的反向需要a，正弦的反向需要原来的角度。再找右下角，第二个输入同时走过乘法和正弦，两条路都要贡献梯度。图中的两个函数换成真实网络的两个任务头，道理相同。

回到作业时间。先算`loss.backward()`，然后在新一轮增加`p.mean()`作为第二项。这个故意设计的偏移项只用于观察梯度如何汇合，不建议用它优化作业预测。

```python
p.retain_grad()
loss.backward()
print(p.grad[0].item(), model.weight.grad.item(), model.bias.grad.item())

model.zero_grad(set_to_none=True)
p = model(x)
p.retain_grad()
main = (p - y).square().mean() / 2
extra = p.mean()
(main + extra).backward()
print(p.grad[0].item(), model.weight.grad.item(), model.bias.grad.item())
```

|第一行x为−1|主损失传回|额外均值项传回|相加后|
|---|---:|---:|---:|
|对第一行预测的梯度|−2/64|1/64|−1/64|
|对斜率的梯度，合计全部64行|−1|所有x的平均值0|−1|
|对偏置的梯度，合计全部64行|−4|1|−3|

初始预测全为0，额外项的值也是0。两次总损失都是9，但偏置收到的梯度从−4变成了−3。一个函数在某一点取值为0，斜率仍然可以非零。若要排查两个训练脚本是否相同，只比较损失数值会漏掉这类差别。

### 进入C++引擎看一次交接

[2.9.1版Engine源码](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/csrc/autograd/engine.cpp)中，可以先找`Engine::execute`、`compute_dependencies`和`evaluate_function`。把它们当成一次反向的入口、准备和执行。下面只跟随普通的一阶反向，忽略钩子、重入和编译路径。

|阶段|引擎做什么|在双分支例子里看什么|
|---|---|---|
|创建GraphTask|为这一次反向保存依赖、未就绪的输入、完成状态等|模型没换，第二次调用仍有自己的任务状态|
|统计依赖|从反向起点遍历相关边，记录各节点还要等多少份贡献|p对应的线性层反向有两路输入贡献|
|第一支算完|沿边找到目标节点，将梯度按槽放入InputBuffer，减少剩余计数|还差一路，暂留在未就绪记录里|
|第二支算完|相同槽的贡献相加，剩余依赖降为0|完整的预测梯度终于到齐|
|进入ReadyQueue|把节点及已备好的输入封装成可执行任务，送入对应就绪队列|线性层反向现在才可继续|
|运行与收尾|工作线程取出任务，执行局部反向，继续投递，按需释放保存值|两条叶子路径分别得到−1和−3|

可以对照[GraphTask字段](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/csrc/autograd/graph_task.h)里的`dependencies_`与`not_ready_`。前者记还差几份，后者帮忙保存已经到手的东西。就绪队列调度的是反向节点。CUDA流负责设备上的执行顺序，一个节点可能发起多个设备操作。反向返回时主机端的引擎已完成这次调度工作，GPU仍可能有排队的计算。计时和跨流消费还要按上一章的方法处理。

## 两种相加容易混淆，别让上一步的结果混进来

第一次相加发生在本次反向内部，两个任务头共享p。第二种发生在叶子上，[AccumulateGrad](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/csrc/autograd/functions/accumulate_grad.cpp)会把本轮贡献累加进已有梯度。若两轮实验之间忘记清除，最后看到的会是−2和−7。正常训练中也可以刻意利用这一点，把多个小批的梯度累起来，再统一更新。要得到全批均值，应按每批有效目标数加权，不能把任意多个小批均值直接相加。

|想完成的事|可用操作|会多保留什么|
|---|---|---|
|检查第一行预测的梯度|在反向前调用`p.retain_grad()`|中间张量p自己的梯度，普通非叶子默认不留|
|在同一份前向上做两次反向|第一次传`retain_graph=True`，最后一次按默认释放|下一次还要用到的反向保存值|
|继续研究梯度本身的导数|用`torch.autograd.grad`并按需设置`create_graph=True`|对可微的求导运算继续建图|
|只拿返回值检查某个参数|调用`torch.autograd.grad(loss, model.weight)`|默认返回梯度元组，不为该叶子额外累加到.grad|
|切断一条路径、保留数值|用`p.detach()`|与原张量共享存储，若还要隔离修改则再做clone|

表中对loss求导的操作都要在可用的图上执行。上一个代码块已经反向完毕，再对这份损失直接调用，通常会遇到保存值已释放的错误。手里仍能打印`loss.grad_fn`，也不能据此判断中间值还在。两项损失可以一起求导时，像前面那样先加起来做一次反向，通常更省事。接口区别见[backward](https://docs.pytorch.org/docs/2.9/generated/torch.autograd.backward.html)与[grad](https://docs.pytorch.org/docs/2.9/generated/torch.autograd.grad.html)。

这里再区分两种节省工作的方法。在`torch.no_grad()`里跑整段评估，进入这段代码时就不为普通运算记录反向图。先做一次完整训练前向，再对结果调用`detach()`，前向建图开销已经发生，其他引用也可能继续持有原图。若想把某一支接到新的学习任务上，同时阻止它改动原模型，可以只把这条支路的输入分离，再让后面的新参数正常求导。

## 没有给x求导，为什么改x也会报错

斜率梯度需要把每一行输入乘上对应的预测梯度。引擎必须能找到前向当时的x。类似地，平方的反向还需要当时的残差r。保存张量有时只保留对底层数据的引用，也可能经过打包或解包。不能把每次保存都当成复制一整份，也不能假定以后拿到的Python对象必然相同。

下面故意借一个共享存储的别名修改输入。使用副本保护原练习数据，最后清掉这次失败可能留下的部分梯度。

```python
model.zero_grad(set_to_none=True)
local_x = x.clone()
bad = (model(local_x) - y).square().mean() / 2
local_x.detach().add_(1)
try:
    bad.backward()
except RuntimeError as exc:
    if "modified by an inplace operation" not in str(exc):
        raise
    print("前向输入已被修改，丢弃本次结果")
else:
    raise AssertionError("预期出现版本冲突")
finally:
    model.zero_grad(set_to_none=True)
```

普通张量的原地写入会推进版本计数。在本例的默认保存路径中，[SavedVariable](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/csrc/autograd/saved_variable.cpp)解包时发现当前版本与保存时不同，拒绝继续使用已经变过的输入。修复办法是等反向结束再改，或者先复制出独立存储供另一段代码修改。没有需要解包的旧值时，可能不会触发这个检查，所以还要独立验证计算语义。

回到两台机器。先在A100和H200上分别用一张卡做主损失，核对−1、−4，再运行双分支对照−1、−3。单机八卡每进程连续取8条，两机16卡每进程取4条。因为当前数据按四行循环，各进程的局部均值相同，漏同步也可能碰巧正确。换成按x排序再分配，才能观察不同局部梯度怎样在多卡间汇合。第7章继续看这项通信工作。下一章先解决眼前的事，反向已经用完的那些值，什么时候才真的腾出了显存？
