# 从ATen到CUDA内核，64个预测值是怎样算出来的

同事把`nn.Linear(1, 1)`放到H200，发现性能记录里，矩阵乘前面还有一次拷贝。输入在显存，权重也在显存，为什么还要拷贝？如果把H200换成A100，这次拷贝就会消失吗？

先把问题缩到一个位置。第0行输入是−1，斜率和偏置都是0。完成线性层后，显存里要有一个地方存下预测值0。计算`p = x×w + b`时，谁提供最初的b，谁把新结果写回去？弄清这个问题，就能看懂记录里的很多额外工作。

## 一、先把一条Python语句拆成五件事

本章沿用第7章的作业耗时实验。单进程先看64行，输入x由−1、0、0、1重复16次，目标y为2x＋4，形状都是[64,1]。x和y不求梯度，模型参数求梯度。默认FP32，普通连续张量，关闭自动混合精度，按PyTorch v2.9.1的即时执行路径推演。示例在CPU上核对数值。跟踪CUDA路径时，假定模型、输入和目标已在同一张卡上，计算不包含数据从主存进卡的过程。

```python
import torch

x = torch.tensor([-1., 0., 0., 1.]).repeat(16).reshape(64, 1)
y = 2 * x + 4
model = torch.nn.Linear(1, 1)
with torch.no_grad():
    model.weight.zero_()
    model.bias.zero_()
p = model(x)
r = p - y
q = r.square()
avg = q.mean()
loss = avg / 2
```

|步骤|前四行或标量的初值|输出形状|主要困难|
|---|---|---|---|
|带偏置的矩阵乘|0、0、0、0|[64,1]|先确定偏置在哪里相加|
|减去标签|−2、−4、−4、−6|[64,1]|两份输入怎样找到相同位置|
|逐项平方|4、16、16、36|[64,1]|怎样让相邻线程高效读取|
|取均值|18|零维|多处的结果怎样汇到一个地方|
|除以2|9|零维|只有一个数也可能需要提交一次工作|

ATen提供的是张量操作及其实现入口。真正交给GPU并行执行的一段程序叫CUDA内核。程序可以通过矩阵计算库间接启动内核，也可以由PyTorch的CUDA代码直接启动。上表有五行，只说明数学上要算什么。要数实际启动了几次，还得继续读具体实现，再用现场轨迹确认。

## 二、从addmm追到那次额外拷贝

先约定矩阵乘的三个尺寸。M是输入有多少行，K是每行有多少特征，N是每行要输出多少数。线性层权重按[N,K]保存，计算时把它当作[K,N]来读。这里M＝64，K＝1，N＝1。底层库为了配合行列布局可能交换操作数和转置标记，库调用里的字母顺序不一定与纸面一致。

带偏置的二维线性层可走`addmm`。它计算`β×self + α×mat1×mat2`。这里self是偏置，mat1是x，mat2是转置后的权重，α和β都是1。通用矩阵乘通常简称GEMM。它可以把矩阵乘的结果和输出缓冲区里已有的数相加。现在的问题恰好是，偏置只有一个数，输出缓冲区却要有64行。

打开[CUDA版addmm的分支判断](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/Blas.cpp#L336-L438)，从`useLtInterface`的初值往下读。这里区分两种处理方式。第一种把偏置的地址告诉cuBLASLt，让矩阵计算在收尾时处理偏置。第二种先准备一块已经填入偏置的结果，再按普通GEMM的方式累加。

|依次检查的条件|本例|换成输入和输出各有4096个特征|
|---|---|---|
|独立输出，允许使用带偏置的Lt路径|假设允许|假设允许|
|β为1，偏置为一维，长度与输出宽度相同|长度1|长度4096|
|偏置和二维输出连续，数据类型受支持|FP32，满足|假设同样满足|
|转置权重的两个维度是否都大于1|[1,1]，不满足|[4096,4096]，满足|

两列都假设使用按CUDA 12.1或以上构建的NVIDIA版本。源码的旧构建分支还有尺寸与步幅检查。旧分支同样要求转置权重的两个维度大于1。代码注释解释了这个限制的背景，某些单行或单列输入会在向库询问算法时遇到参数错误。

**因此，单纯把64行加到六万行也过不了这一关。** 变大的是M，条件检查的却是K和N。只把输出改成4096，仍然保留单个输入特征，也过不了。更换GPU型号不会改变[1,1]的形状。

接下来对照源码第417至433行。`expand_size`先把同一个偏置逻辑上扩展到64行。可以把它理解成每一行都指向同一处原始数据。随后`copy_`才把展开后的值写进实际的输出缓冲区。前者可以只改变看法，后者需要做数据工作。本次β等于1，偏置恰好初始化为0也不会把β改成0。下一步矩阵乘便能把结果加到这里。

|观察到的现象|能得出的判断|还要查什么|
|---|---|---|
|有`aten::expand`|存在形状扩展|底层存储是否共用|
|有`aten::copy_`|有写入目标张量的操作|源与目标设备、形状、是否广播|
|看到一个GPU逐元素内核|可能正在填充输出|与哪一次主机操作关联|
|有主机到设备传输记录|确有跨主机和设备的搬运|检查取数、类型转换及临时输入|

在本例中，把一个显存中的数复制到64个位置可以由GPU线程完成。只凭`copy_`就去换网卡或给数据加载器多加进程，容易找错地方。

### cuBLAS和cuBLASLt还在哪一步做选择

普通路径在[矩阵乘调用处](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/Blas.cpp#L574-L635)把指针、尺寸、转置标志和相邻行列的间距交给封装层。再看[FP32后端选择](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/cuda/CUDABlas.cpp#L1282-L1300)，若优先后端选了cuBLASLt，普通GEMM也有走Lt实现的入口。按传统cuBLAS实现继续追，则能找到[单精度矩阵乘cublasSgemm](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/cuda/CUDABlas.cpp#L1037-L1047)。所以我们刚才排除的是这个算例的带偏置Lt分支，不能顺带断言整个程序从未使用Lt。

大矩阵通过初筛后，程序还要描述数据类型、矩阵布局、偏置和可用工作空间。看[带偏置的算法查询与调用](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/cuda/CUDABlas.cpp#L1530-L1716)，库会依据这些条件找可用算法。若没有找到合适算法，或者执行返回了可回退的失败标志，调用者可以[关闭该分支再试](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/Blas.cpp#L551-L577)。进入判断分支、算法查询成功、最终采用哪一个内核，是三个不同的观察点。

## 三、把矩阵乘交给一组线程

![线程块怎样协作计算输出矩阵的一小块](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/_images/matrix-multiplication-with-shared-memory.png)

NVIDIA CUDA编程指南原图 · 线程块怎样协作计算输出矩阵的一小块　[看原图](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/_images/matrix-multiplication-with-shared-memory.png) · [出处](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html)

先盯住右下方黄色的C小块。要算出其中的一个数，沿左边A取一行，沿上方B取一列，对应位置分别相乘再求和。相邻的输出共享许多输入。若每个线程都独自从远处读完整的一行一列，就会重复取数。

图中一个线程块负责一块输出。沿A的横向和B的纵向，每次各取一小块，先合作放进同一块内线程可用的共享内存。等数据齐了，每个线程取出需要的部分，把局部乘积累加在寄存器里。等大家读完，再把下一批输入搬进来。最后只写一次累积结果。图中的两个等待分别防止读到没搬完的数据、覆盖别人还没读完的数据。

假设每个小块都是16乘16。只看一次搬运，读进A和B各256个元素，计算16×16×16＝4,096次乘加。若每个输出都各自取16对数，朴素算法会发出8,192次标量读取。协作后只需为这两块输入取512个元素。差异来自重复使用，实际高带宽显存流量还取决于缓存。这个例子用来解释原理，无法据此认定某版cuBLAS也选16乘16。

|概念|放到这次乘法里怎样理解|
|---|---|
|网格Grid|这次启动总共安排多少线程块|
|线程块Block|一组能共享片上暂存区、能在块内同步的线程|
|流式多处理器SM|容纳线程块，分配寄存器、共享内存等资源|
|线程束Warp|32个线程组成的调度单位，遇到边界时部分线程可能不参与|
|寄存器|线程保留中间累加值的常用位置，需求过大时可能溢出到其他存储|

主机向流提交一次内核启动，把网格、块大小、所需的动态共享内存和参数交给运行时。GPU把可执行的线程块分配到能容纳它们的SM。一个SM可以同时容纳多个块，实际数量受每块资源需求限制。某个线程束等数据时，调度器可以给另一个就绪线程束发指令。只有一小块工作时，再多的空闲SM也不能凭空多出独立任务。

## 四、减法和平方为什么换了一套实现

减法不必让每行读一整列。给定一处输出，只需找两处输入。打开[减法的实现入口](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/BinaryOps.cpp#L433-L437)，会看见它把系数取负后交给加法入口。再看[平方的实现](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/UnaryOps.cpp#L772)以及[CUDA幂运算对指数2的处理](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/PowKernel.cu#L146-L155)，普通浮点平方最终可以直接写成元素自身相乘。

这类运算经常共用TensorIterator。可以把它理解为一份遍历说明，描述输出需要多少个位置、每个位置如何找到输入，以及数值类型如何配合。[构建过程](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/TensorIterator.cpp#L1497-L1523)先处理形状、类型和设备，能快速设置时就直接完成。否则计算广播后的步幅，尝试改变遍历次序、合并相邻维度，减少地址计算。

用CPU做一个小实验。四个数相同，但排列方式不同。左侧地址连续，右侧每隔一个值取一次，−99只用来填空。

```python
import torch

p = torch.zeros(4, 1)
packed = torch.tensor([2., 4., 4., 6.]).view(4, 1)
storage = torch.tensor([2., -99., 4., -99., 4., -99., 6., -99.])
spaced = storage[::2].view(4, 1)
for target in (packed, spaced):
    loss = (p - target).square().mean() / 2
    print(target.shape, target.stride(0), loss.item())
```

两次结果都是9。第一维步幅分别为1和2，表示相邻行相隔几个元素。FP32每个元素4字节，所以两份标签的相邻行地址分别相隔4和8字节。减法的输出还可以重新连续排列，后续平方不一定继承标签的步幅。

在GPU上，对照[无类型转换时的两种遍历路径](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/CUDALoops.cuh#L637-L667)。连续情形有机会一次处理多个相邻元素，仍要检查地址对齐和末尾是否剩下零头。另一种路径可以按输出编号计算各自的字节偏移。再看[提交内核的代码](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/CUDALoops.cuh#L288-L349)，当前CUDA流作为启动参数传入。64个数不一定正好分给64个线程，一个线程可以处理多个数，末尾也可能有空闲线程。

### 从每条线程的地址算到整个线程束

![连续读数的起点偏移后多触及一个扇区](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/_images/misaligned-sequential-addresses.png)

NVIDIA CUDA最佳实践指南原图 · 连续读数的起点偏移后多触及一个扇区　[看原图](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/_images/misaligned-sequential-addresses.png) · [出处](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/index.html)

图中的横轴是字节地址，每格32字节。红格表示这一组读数触及的范围。以A100和H200上的一条普通标量加载指令为例，假定32个线程都在工作，每个读4字节。若第一处地址在32字节边界上，连续的128字节正好落在四个扇区内。整体向右挪4字节，用到的数没增加，首尾却各占了一个不完整的扇区。

![相邻线程隔一个元素读取时的地址分布](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/_images/adjacent-threads-accessing-memory-with-stride-of-2.png)

NVIDIA CUDA最佳实践指南原图 · 相邻线程隔一个元素读取时的地址分布　[看原图](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/_images/adjacent-threads-accessing-memory-with-stride-of-2.png) · [出处](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/index.html)

第二张图看箭头落点。相邻线程隔一个数取下一个，红框里一半元素被跳过。以起点对齐为例，第0个线程取字节0至3，第31个线程取248至251。合并请求时要覆盖八个32字节扇区。

|读取方式|有用字节|涉及扇区|有用字节占所涉及扇区的比例|
|---|---:|---:|---:|
|对齐连续|128|4|100%|
|连续但偏移4字节|128|5|80%|
|起点对齐，步幅2|128|8|50%|

这些数字属于一次假设的访问。相邻线程束可能复用越界的扇区，缓存也可能直接命中。表里的50%不能直接换算成训练速度减半。是否值得先做一次连续拷贝，还要看后面会重复使用多少次。

## 五、64个平方怎样汇成一个损失

本例每四行平方和为72，16组共1,152。取均值需要把所有行的意见合在一起。看[均值实现](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/ReduceMomentKernel.cu#L38-L65)，缩放因子由输出元素数除以输入元素数得到。这里是1/64，均值18。最后的除以2属于另一个张量操作，得到9。

[归约内核](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/Reduce.cuh#L635-L665)给出了一种协作方式。线程先在自己手里累加若干值。若参与同一结果的线程跨越多个线程束，可以先借共享内存存放部分和，在块内同步后逐步合并。剩下一个线程束内的部分可以通过线程束交换指令传递寄存器里的数。更大的任务若要跨块汇总，还可能用到[额外的部分结果缓冲区](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/Reduce.cuh#L781-L827)。这些步骤按配置选择，小样本不一定全部经过。

|按本课连续分片|每进程输入行数|平方和|本地均值|本地损失|
|---|---:|---:|---:|---:|
|一张卡|64|1,152|18|9|
|一台八卡A100或H200|8|144|18|9|
|两台合计十六卡|4|72|18|9|

每个进程在本卡完成这次均值计算。各卡恰好都有完整的四行组合，所以本地结果相同。把全部64行按输入大小排序后再跨进程分片，这个等式就可能消失。卡内归约、跨卡同步梯度和额外汇总日志要分开查。

**最后做一次数量级判断。** 仍用64行，只把输入与输出宽度都换成4096。按每次乘加算两次浮点运算，矩阵乘从约128次变成约21.47亿次，未另计偏置。前者适合验证结果，后者才有更多独立计算可以分配。即便如此，也要分别记录两机实际采用的算法、数值精度、内核时长和读写情况。不能根据A100和H200的峰值规格推断一个只有两个参数的模型会快多少。
