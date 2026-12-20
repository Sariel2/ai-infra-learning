# 04 用Nsight Compute读内核

把第418步前向里第4到6毫秒的长条放大，记下函数名。重新采集后，Nsight Compute给出一份很详细的报告，内核时长却只有几十微秒。你会先怀疑计时，还是先查报告选中了谁？

同一个逐元素模板可能被激活函数、损失和反向计算反复调用，输入大小也各不相同。只按函数名取第一次，很可能抓到了预热，甚至是另一个张量。**这节课从确认一次启动的身份开始，最后用一条加载指令检查报告给出的线索。**

## 1 从设备时间线反查谁提交了这次工作

第418步是合成的A100八卡训练记录。rank 0前向从第2毫秒到第8毫秒，目标是中间那次持续2毫秒的融合逐元素内核。真在Nsight Systems里查时，先点GPU流上的内核，再沿关联信息回到发起它的CUDA API调用。函数名相同的两次启动，在同一份追踪里可以用提交时刻和关联编号区分。

为什么要回到主机？假设CPU在第3.1毫秒提交了内核，第3.3毫秒就离开了标记为`forward`的代码范围。GPU要等前面的工作结束，第4毫秒才真正开始执行。若要求GPU长条必须落在CPU标记的时间区间内，你会漏掉这次前向。NVTX是程序给主机代码加的标记，筛选启动时，要查发起调用的线程当时进入了哪一层标记。

|从Systems记录的内容|另起一次Compute采集时怎么用|
|---|---|
|进程所属的训练角色、设备和提交线程|确认采的是同一类工作。进程号、线程号可能重分配|
|主机调用所在的NVTX范围|把搜索范围限制在训练步里的前向|
|函数名、模板参数和输入规模|先分辨同名调用是否处理不同形状|
|网格大小、线程块大小、动态共享内存|拿到报告后回查启动配置|
|同一范围内的提交顺序|在下一次相同程序运行中数到目标启动|

关联编号用于串起一份追踪内的事件，换一次运行未必相同。不同流里，设备上先开始的也未必先提交。要把顺序写进采集命令，按符合筛选条件的**启动顺序**数。

![一次内核提交时所在的两层NVTX范围](https://docs.nvidia.com/nsight-compute/_images/profiler-report-pages-nvtx.png)

NVIDIA Nsight Compute原图 · 一次内核提交时所在的两层NVTX范围　[看原图](https://docs.nvidia.com/nsight-compute/_images/profiler-report-pages-nvtx.png) · [出处](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html#profiler-report-pages-nvtx)

看左边的Push/Pop Stack。外层是`starting_cuda`，内层是`starting_kernel_execution`。右边是相关API调用编号。它记录了提交时所在的上下文，没有告诉你两层各花了多少毫秒。我们的练习要在相同位置核对`train_step`与`forward`。

## 2 用单卡练习把范围缩到一次启动

先在八卡A100服务器上取一张分配给自己的卡。在本专题目录用[单步实验](step_probe.py)练习，命令只启动自己的单进程程序。它在设备上用32行合成样本运行两层线性网络，包含ReLU、均方误差和SGD。它没有DDP通信，也没有保证生成题设中那段融合内核。别在这20步里寻找第418步。

先确认本机工具版本和报告章节。若已经有这组参数的Systems记录，直接用它选目标。否则给每轮采集取一个未使用过的输出名。下面按[Systems命令说明](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)只跟踪CUDA和NVTX，关闭CPU采样和上下文切换追踪。

```bash
nsys --version
ncu --version
ncu --list-sections
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o a100-forward-01 \
  python3 step_probe.py --cuda --steps 20 --warmup 5 --mode trace
```

打开`a100-forward-01.nsys-rep`。脚本先执行5步预热，完成同步后才启用标记。接下来的20步，每步都有`train_step`，里面分别是`forward`、`backward`和`update`。选前向中一个反复出现、网格大小可辨的内核。在前三个带标记的步骤里，查它每步出现几次。

现在做一道计数题。假设每个前向都有两次同名启动，第一次处理较大的张量，第二次处理较小的张量。目标是第4个带标记前向的第二次。前三步各跳过2次，第4步还要跳过1次，共跳过7次。若每步只有一次同名启动，目标改为第4步那一次，只跳过3次。**预热没有这些标记，不能再多加5。**

根据自己的记录，在终端依次输入不含模板和参数的函数名、要跳过的匹配次数。若只想核对首次匹配，第二个输入填0。以下用Bash，保持在同一个终端，后面的命令还会用到这两个变量。

```bash
{
  IFS= read -r -p '输入函数名 ' kernel_name
  read -r -p '输入跳过的匹配次数 ' skip
  if [[ -n "$kernel_name" && "$skip" =~ ^[0-9]+$ ]]
  then
    ncu --nvtx --nvtx-include 'train_step/forward' \
      --kernel-name-base function --kernel-name "$kernel_name" \
      --launch-skip "$skip" --launch-count 1 --clock-control none \
      --section LaunchStats -o a100-launch-01 \
      python3 step_probe.py --cuda --steps 20 --warmup 5 --mode trace &&
    ncu --import a100-launch-01.ncu-rep --page details
  else
    printf '请重新输入函数名和非负整数\n'
  fi
}
```

对照[Nsight Compute命令行手册](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)。这里的斜杠分开紧挨着的两层push/pop范围。只写内层时要用`forward/`，保留末尾斜杠。`--launch-skip`只数匹配的启动，`--launch-skip-before-match`从筛选前就开始数，两者不能互换。`--launch-count 1`限制报告里的目标启动数。

第一轮只要Launch Statistics。先比对设备、函数、网格和块尺寸。网格不符，先回查同名函数的次序。不同模板共用短函数名时，可改用`--kernel-name-base demangled`并匹配含参数的完整名字，按新的筛选范围重新计数。若调用次序本身不稳定，先构造能重复的输入和执行路径，再讨论两次结果。

## 3 把计算和访存拆开读

确认目标后，才值得为它多收几组计数器。先核实本机列出了下面的章节。个别版本没有某一项，就去掉该项，记下哪些判断缺少数据。`--clock-control none`让工具不主动锁频，实际频率仍可能变化。下面明确选择内核重放和缓存刷新，便于把采集条件写进实验记录。

```bash
ncu --nvtx --nvtx-include 'train_step/forward' \
  --kernel-name-base function --kernel-name "$kernel_name" \
  --launch-skip "$skip" --launch-count 1 --clock-control none \
  --replay-mode kernel --cache-control all \
  --section LaunchStats --section SpeedOfLight \
  --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
  --section MemoryWorkloadAnalysis_Tables -o a100-detail-01 \
  python3 step_probe.py --cuda --steps 20 --warmup 5 --mode trace &&
ncu --import a100-detail-01.ncu-rep --page raw
```

在图形界面打开同一个报告，先看Details页，再回原始表查单位。按[官方各分析章节的定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)，可以依次回答下面的问题。

|报告位置|这一页能告诉你什么|还要查哪一步|
|---|---|---|
|SpeedOfLight|Compute和Memory各自有多接近相应吞吐上界|展开找贡献最大的组成项，别把两个百分比当作时间占比|
|ComputeWorkloadAnalysis|每周期指令和不同执行管线的使用情况|查忙的是哪类指令，是否对应你拿来算FLOP的那一部分|
|MemoryWorkloadAnalysis|访存硬件忙、接口带宽紧，还是访存指令管线接近上限|分别看Mem Busy、Max Bandwidth、Mem Pipes Busy|
|MemoryWorkloadAnalysis_Tables|L1/TEX、L2和设备显存分别接了多少请求、处理了多少数据|固定Load或Store、访问类型和层次后再相除|

假设报告里Compute为65%，Memory为85%，相加超过100%并不矛盾。多个硬件单元可以同时推进，两列的分母也不同。若85%来自L1/TEX，设备显存吞吐却很低，优先查每条加载让L1/TEX处理了多少扇区。若85%来自DRAM，再查读和写各占多少，有没有本来可以留在片上的中间结果。

回到合成内核。2.4GB除以2毫秒是1.2TB/s，按课堂的1.5TB/s上界算出80%。这个80%只描述给定口径下的HBM带宽。报告里的Memory可能受别的单元主导，甚至采用不同的持续峰值基准。两列不相等时，先核实口径。

## 4 同样是每次请求8个扇区，谁值得改

在L1/TEX表里先找到Global Load。对这里讨论的普通全局加载，一条线程束加载指令向这一级发出一次请求。硬件把参与线程的地址放在一起，按覆盖到的对齐32字节区域组织访问。每个区域叫一个扇区，也叫sector。多个线程用到同一扇区，就有机会合并处理。

设有32个线程都参与，起始地址按32字节对齐。每条业务记录有两个相邻的FP32字段，分别是价格和数量，合计8字节。现在比较两条在机器指令里确实采用了不同加载宽度的路径。

|一组32条记录|甲只读价格|乙一次读价格和数量|
|---|---:|---:|
|每线程本次加载的宽度|4字节|8字节|
|相邻线程的起始地址间距|8字节|8字节|
|整组实际需要的不同字节|128|256|
|触及的扇区|8|8|
|扇区覆盖的字节|256|256|

第一扇区的四条记录，甲只要偏移0、8、16、24处的四个价格，32字节里只用16字节。乙每条记录把两个字段一起要，整块都用上了。如果后续一直只读价格，把价格单独连续存放，理论上可以把甲的一次请求从8个扇区降到4个。乙本来就要256字节，给它也定4个扇区的目标，连数据都装不下。

现在拿一张合成表反推。1000次加载请求，共8000个扇区，对应`8000×32＝256000`字节，平均每次8个扇区。只有在确认每条都是甲那样的指令、活跃线程和对齐方式也一致时，才有依据估算这一层能少覆盖128000字节。若有些加载是乙，或者不同指令混在同一行，还要看源代码对应的机器指令和各自执行次数。

还有两个容易查错的位置。第一，若编译器把乙拆成两次32位加载，就要把两条指令一起数。第二，L2请求按缓存行组织，一次L2请求最多涉及同一条128字节缓存行中的4个扇区。不能把L1/TEX那行的8直接搬到L2表。即便上层减少了扇区，下层原本就可能命中缓存，还得继续核对设备流量。

## 5 为什么只选了一次，工具却要跑好几遍

硬件能同时读取的计数器有限。若一轮放不下所选指标，Nsight Compute会把它们分到多轮采集，这叫重放，也叫replay。`--launch-count 1`选中一次逻辑启动，仍然可能发生多轮重放。查看[重放机制](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#replay)，有两种情况尤其值得区分。

|采集方式|为下一轮做了什么|容易影响哪个判断|
|---|---|---|
|Kernel Replay|需要多轮时，先保存内核可访问的设备内存，后续轮次前恢复被它写过的部分|保存和恢复有额外开销，缓存里原先有哪些数据也不能靠恢复内存还原|
|Application Replay|每轮重新运行程序，再匹配对应的启动|输入顺序、算法选择或并发次序若变化，可能无法对应同一份工作|

本例选`--cache-control all`，每轮内核重放前刷新缓存，方便重复，却可能打破刚由前一个内核留下的复用。若要研究前序工作预热缓存的作用，可在可重复的单进程实验里另做一组`--replay-mode application --cache-control none`，保留同样的筛选范围。两组同时改变了重放和缓存条件，差值只能提示需要进一步隔离变量。

例如，新的报告显示HBM读取更多、时长也更长，先查两份报告的缓存策略与频率。再关闭工具，用同一组输入单独计时。不能把保存、恢复、重复执行所占的整个命令时长，当作正常训练一步的耗时。对依赖其他进程同步的集合通信，也不要直接套用这套单内核练习，孤立重放会改变原来的并发条件。

## 6 两台机器各交一份能复查的判断

换到H200服务器，另取一张已分配的卡，把输出名中的`a100`改为`h200`。从Systems重新找调用。两台机器上的库可能为相同层选择不同实现，不能沿用另一边的短函数名和跳过次数。保留相同模型、输入、步数和精度，若融合范围不同，先回到同一段前向比较，再分别解释里面的内核。

|现场现象|先做的检查|暂时能得出的结论|
|---|---|---|
|报告中没有内核|核对`--mode trace`、NVTX层次、函数名格式和跳过次数|没有匹配到目标，不能记作零耗时|
|提示`ERR_NVGPUCTRPERM`|按[官方权限说明](https://developer.nvidia.com/ERR_NVGPUCTRPERM)核对作业与宿主机的性能计数器授权，由管理员处理|普通CUDA程序能跑，不代表能读取硬件计数器|
|两边都显示8个扇区一次|先核实访问层次、指令宽度和活跃线程数|缺少这些条件就不能判定哪边合并得更好|
|上层扇区数减少，整步仍没变快|回查L2命中、HBM流量、无分析器计时和其他rank的等待|这一处改动还没有证明能缩短训练|

最后把报告合上，试着说出你选中了哪一次启动，哪一组计数支持你的判断，改变什么条件能推翻它。比如“只读价格却跨过数量字段”这个解释，一旦查到实际是64位成对加载、两个字段都被使用，就得收回。找到这样一条能核实的证据，比记住某个百分比应该低于多少更有用。
