# Tensor怎样找到数据，为什么只留四个数也能占住整块内存

假设你在调试一条训练流水线。每处理完一批样本，就从输入里切下最后四行，准备留到训练结束再复盘。你算过，每行只有一个32位浮点数，四行加起来16字节。可一批批存下去，显存占用一直往上涨。删掉原来的大张量也没用。到底是谁还在用那块内存？

先用普通电脑做一个缩小的实验。我们沿用机器学习第7章的四条作业。每份作业的批块数减2得到输入x，真实运行时间为`y = 2 × x + 4`秒。四行按序重复16次，得到64行。后面会计算`loss = (model(x) - y).square().mean() / 2`。在问GPU怎样执行之前，先确定`model(x)`中的x究竟指向哪64个数。

## 先做一次预测，四行和六十四行各占多少

下面几段程序都能在已有PyTorch的CPU环境中单独运行。所有行列从0编号。我们只讨论普通的、非空的、已经分配内存的步长布局张量，代码固定使用FP32。稀疏张量、只有形状没有真实数据的meta张量等需要另行分析。

```python
import torch

x = torch.tensor([-1., 0., 0., 1.], dtype=torch.float32).repeat(16).reshape(64, 1)
tail = x[-4:]
saved = tail.clone()
for name, t in [("x", x), ("tail", tail), ("saved", saved)]:
    print(name, tuple(t.shape), t.stride(), t.storage_offset(),
          t.numel() * t.element_size(), t.untyped_storage().nbytes())
print("same object", tail.contiguous() is tail)
print("same values", torch.equal(tail, saved))
```

|名字|形状|步长|起始偏移，单位为元素|按逻辑元素算的字节|底层存储字节|
|---|---|---|---:|---:|---:|
|x|64×1|1，1|0|256|256|
|tail|4×1|1，1|60|16|256|
|saved|4×1|1，1|0|16|16|

第一行的`repeat(16)`把四个值实际重复写出16份。原来的四个值占16字节，这次得到64个值，共256字节。紧接着改形状，把它们看成一列。`x[-4:]`把读取起点移到第60个元素，留下四行。检查最后两列，tail只需要读16字节，底下整段256字节仍然由它引用。`clone()`为四行另做一份拷贝，saved才有自己的16字节。

这里还埋着一个陷阱。最后两个判断都为真。调用`tail.contiguous()`没有拿到新对象，因为这四行本来就连续。两份张量数值相等，也没告诉你它们是否共用数据。先把**有几个值、值放在哪里、谁还在引用它们**三个问题分开，就能解释训练结束前一直涨的那部分内存。

## 从Python名字往下，哪一层真正管字节

![两个张量各自描述数据并引用同一份存储](https://blog.ezyang.com/img/pytorch-internals/slide-11.png)

Edward Z. Yang，PyTorch内部结构讲义原图 · 两个张量各自描述数据并引用同一份存储　[看原图](https://blog.ezyang.com/img/pytorch-internals/slide-11.png) · [出处](https://blog.ezyang.com/2019/05/pytorch-internals/)

先看右边的Storage，再沿两根箭头向左看。只要还留着灰色的那个张量，黑色的那个即使消失了，右边的数据也必须可用。图中两份张量各自有大小、步长、起点。这正好解释了为什么x和tail可以给出不同的形状。

这张图来自2019年的讲义。右下角把dtype写在存储一侧，反映了当时的表达方式。对照PyTorch v2.9.1源码，本课通过`untyped_storage()`看一段无类型的字节，用张量自己的dtype解释每个元素。张量在GPU上时，Python对象、管理信息和指向显存的指针仍可以由主机程序操作。问一次形状通常不需要把64个浮点数传回CPU。

|要查的层次|这一层保留什么|对照v2.9.1的入口|
|---|---|---|
|Python张量对象|Python名字引用这个对象，底层包装中有C++张量句柄|[THPVariable中的cdata](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/csrc/autograd/python_variable.h#L17-L22)|
|C++张量句柄|通过带引用计数的指针管理TensorImpl，复制句柄无需复制元素|[TensorBase中的impl_](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/core/TensorBase.h#L949-L952)|
|TensorImpl|保留形状与步长、存储偏移、元素类型、设备和对存储的引用|[TensorImpl的成员](https://github.com/pytorch/pytorch/blob/v2.9.1/c10/core/TensorImpl.h#L2878-L2945)|
|Storage和StorageImpl|存储句柄指向被管理的存储对象。可以在其中找到数据指针、字节数和分配器信息|[StorageImpl的成员](https://github.com/pytorch/pytorch/blob/v2.9.1/c10/core/StorageImpl.h#L329-L350)|

试着在程序里加上`other = x`。这个赋值只是让另一个Python名字也指向x，对应`other is x`。而`tail = x[-4:]`创建了另一个张量视图，允许它有不同的元数据。两者底层仍引用同一块存储。把`other`重新绑定到一个新对象不会改动x，但在tail上原地改一个值，x中对应的那一格也会变。

### 为什么同一块存储能有不同的第一个地址

![从行列下标和步长算出第三个元素的位置](https://blog.ezyang.com/img/pytorch-internals/slide-08.png)

Edward Z. Yang，PyTorch内部结构讲义原图 · 从行列下标和步长算出第三个元素的位置　[看原图](https://blog.ezyang.com/img/pytorch-internals/slide-08.png) · [出处](https://blog.ezyang.com/2019/05/pytorch-internals/)

从左下角的`tensor[1, 0]`开始读。行索引为1，行步长为2。列索引为0，列步长为1。要从起点往前数`1 × 2 + 0 × 1 = 2`个元素。索引0的位置放着数字1，再数两格就是数字3。右侧示例地址从十六进制的0x10走到0x18，差8字节。每格4字节，所以和左侧算出的两格一致。

现在把起始偏移补回来。设存储的起始字节地址是B，每个元素占s字节，二维张量第一格在存储中的元素偏移是o。行、列步长分别叫r和c。张量第i行第j列的元素地址按下面两步得到。

1. 先数元素，`k = o + i × r + j × c`。
2. 再换算成字节，`地址 = B + k × s`。

本例tail的o为60，所以`tail[2, 0]`相对存储起点是`(60 + 2 × 1 + 0 × 1) × 4 = 248`字节。若手里已经拿到`tail.data_ptr()`，它指向这份张量的第一格，在本例中已经跨过240字节。此时只需再加8字节，别把60个元素的偏移算两遍。右图用于理解线性存储中的位置。真实程序读到的是当前进程和设备上下文里的指针，不能借此推断显存颗粒的物理地址。

## 抽一列和转置，哪一步真的搬了数据

![取第一列时如何隔一个元素向前读](https://blog.ezyang.com/img/pytorch-internals/slide-10.png)

Edward Z. Yang，PyTorch内部结构讲义原图 · 取第一列时如何隔一个元素向前读　[看原图](https://blog.ezyang.com/img/pytorch-internals/slide-10.png) · [出处](https://blog.ezyang.com/2019/05/pytorch-internals/)

左边第一列的1和3看起来挨在一起，右边两格中间却隔着2。把读法改成每次跨两格，只记住起点、长度和步长，便可取到这一列。这里有两个独立问题。一个是建立视图时有没有立即复制，另一个是后续读取时访问是否方便。建立视图几乎不用搬数据，下一步的算子依然可能要跨很远读，甚至先做一次重排。

为了让你能看出访问顺序，先把输入换成位置编号0到11。填成三行四列，第一行的编号是0到3，第二行4到7，第三行8到11。

```python
import torch

a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
u = a[1:, 1::2]
v = a.t()
flat_u = u.view(-1)
flat_v = v.reshape(-1)
for name, t in [("a", a), ("u", u), ("v", v),
                ("flat_u", flat_u), ("flat_v", flat_v)]:
    shared = t.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()
    print(name, t.stride(), t.storage_offset(), t.is_contiguous(), shared)
print(flat_u.tolist(), flat_v.tolist())
u[0, 0] = 50
print(a[1, 1].item(), flat_u[0].item(), flat_v[4].item())
```

|表达式|形状|步长|偏移|和a共用存储|默认格式连续吗|
|---|---|---|---:|---|---|
|a|3×4|4，1|0|是|是|
|u|2×2|4，2|5|是|否|
|v|4×3|1，4|0|是|否|
|flat_u|4|2|5|是|否|
|flat_v|12|1|0|否|是|

看u。行从1开始，列从1开始隔列取值。第一个元素的编号是`1 × 4 + 1 = 5`。沿列向前跨2格，沿行向前跨4格，按行读取依次遇到5、7、9、11。它们不相邻，却有完全相同的间隔。所以`u.view(-1)`能直接描述成长度4、步长2的一维张量。这是一个非连续张量也可以成功使用view的例子。

再看v。交换行列只交换了大小和步长。若按新的行序展开，将得到0、4、8、1、5、9、2、6、10、3、7、11。前两步每次加4，第三步却从8回到1。单个固定步长无法表达。此时`v.view(-1)`会报错，`v.reshape(-1)`可以先复制成能按新顺序读的数据，再返回所需形状。

程序最后一行应输出50、50、5。位置5通过u改写之后，a和flat_u立即看到改动。flat_v中原来排第5位的那个数仍是5。这里比较的是同一进程、同一设备、同时存活的普通非空张量。看到存储起点相同，仍不能直接断言两个切片的元素互相覆盖，例如前四行和后四行就能各用各的区域。

|想做的事|应该先看哪条规则|能验证什么|
|---|---|---|
|只改形状，不允许复制|[view的步长条件](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.view.html)|本例合并u的两维满足4＝2×2，v中1和4×3不相等|
|允许在必要时复制|[reshape的实现](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/TensorShape.cpp#L2064-L2101)|能复用就用新步长，不能复用时可走连续副本。不要依赖每次都会复制|
|让后续算子看到特定内存格式|[contiguous的返回条件](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.contiguous.html)|已经符合时可以返回原张量|
|明确保留一份独立内容|[视图和索引规则](https://docs.pytorch.org/docs/2.9/tensor_view.html)|用clone。基本切片通常共享，使用整数索引张量取一组行则会复制|

`torch.strided`描述这里使用的步长布局。`is_contiguous()`默认检查标准连续格式。四维图像还可以按channels_last内存格式排列，逻辑形状依旧按批、通道、高、宽读，却把一个像素的多个通道相邻存放。判断连续性时要说明检查的是哪种格式。还有一个常见例外，长度为1的维度上没有第二格可以访问，它的步长通常不影响连续性。拿主例64×1做转置，很可能前后都显示连续。因此上面特意选了两维都大于1的矩阵。

## 设备、类型和共享关系要分别检查

```python
import torch

x = torch.tensor([-1., 0., 0., 1.], dtype=torch.float32).repeat(16).reshape(64, 1)
row = x[:1]
many = row.expand(64, 1)
own = row.repeat(64, 1)
print(many.stride(), own.stride())
row.fill_(7)
print(many[-1, 0].item(), own[-1, 0].item(), x[-1, 0].item())
print(x.to("cpu") is x, x.to("cpu", copy=True) is x)
print(x.element_size(), x.to(torch.bfloat16).element_size())
```

`expand`沿第一维的步长是0。64个逻辑位置都落在同一个元素上。`repeat`则真的写出了64份。把第一格改为7，最后一行分别读到7、−1、1。若向展开后的各行写不同的值，多个写入会落到同一格，某些原地算子会直接拒绝。需要逐行修改时，先做独立拷贝。这个实验用的是临时张量，做完重新创建主例的x，不要把改动过的数据带进训练。

[Tensor.to的规则](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.to.html)也值得专门试一次。设备和类型都符合默认请求时，`x.to("cpu")`可以原样返回，显式要求复制才得到另一个对象。把FP32转换成BF16，数值经过类型转换，每个元素从4字节变成2字节。把CPU张量送到CUDA设备，目标数据要在相应设备上可用。记得接住返回值，单独写一行`x.to(device)`不会把Python名字x自动改绑到新张量。

### 只看第一步的损失，能发现标签的形状不对吗

现在重新生成x和标签y，两者形状都是64×1。线性层初始权重和偏置都是0，预测也是64×1。若有人把y的最后一维去掉，变成长度64的向量，做减法时会从末尾维度对齐。预测沿列重复，标签沿行重复，每条预测都会与全部标签比较。广播可以借助步长为0的读法，避免预先做两份大拷贝。普通即时执行下，显式保留的减法结果却真有4096个元素，占16384字节。正确结果只有64个元素，合计256字节。

初始预测全是0，标签平方每个被多算了64次，分母也恰好扩大64倍。两边损失都是9。此时每一行都在学习相同的标签均值4，输入均值又是0，斜率梯度会从−1变成0。最省事的排查办法是在做减法前断言预测与目标形状相同，再检查残差元素个数和第一步梯度。内存突然增大和训练学不动，可能来自同一处形状错误。

### 回到两台八卡机，先把四行的账算对

假设纯数据并行，每个进程一张卡。每个进程先从全局样本编号中挑出自己的一段，再只为本地输入构造独立连续的FP32列向量。表里只统计x的逻辑数据，未计标签、参数、激活、分配器对齐和缓存。

|运行方式|每进程行数|每进程x|全组合计|
|---|---:|---:|---:|
|单进程|64|256字节|256字节|
|八卡A100或八卡H200|8|32字节|256字节|
|两机联合十六卡|4|16字节|256字节|

如果每个进程先把完整的64行送到自己的GPU，再各自切出四行并长期保留视图，十六份完整存储合计会有4096字节。换回开头的问题，先核对[底层存储大小](https://docs.pytorch.org/docs/2.9/storage.html)，再看还留着哪些切片。如果目的只是保留一份小样本做复盘，用`x[-4:].detach().clone()`能同时隔离求导历史和底层数据。只做`detach()`仍会共享存储。旧存储没有使用者之后，分配器也可能先把空间留下复用。进程显存没有立刻回落，需要再去第6节区分活跃分配和保留空间。

现在可以去追下一行了。形状、步长、类型、设备都明确以后，究竟哪段代码读到了它们，并决定让谁执行`model(x)`？
