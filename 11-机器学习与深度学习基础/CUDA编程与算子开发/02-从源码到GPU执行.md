# 从源码到GPU执行，怎样查出A100和H200各自能用哪份代码

上一节的[向量加法程序](vector_add.cu)里只有一个`vector_add`内核，编译命令却写了三行`-gencode`。如果去掉中间给H200准备的那一行，拿到H200上运行，程序还会算出3007吗？

有可能。只要保留了兼容的PTX，驱动也能把它编译成当前GPU能执行的代码。单看答案，分不清哪份代码起了作用。这一节先拆开刚才生成的可执行文件，再用两个只影响当前命令的开关，分别验证预编译代码和即时编译。最后追到一条具体的加载指令，解释为什么全部1003个答案都通过，仍有必要检查内存访问。

## 在可执行文件里找三份设备代码

假设已在Linux环境里用上一节的`nvcc`命令生成`vector_add`。先别运行它，进入放着程序的目录，使用CUDA Toolkit自带的`cuobjdump`。下面是[二进制工具手册](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-binary-utilities/index.html)里的五种检查方式。这里只读文件，不需要启动内核。CPU练习版没有编入CUDA设备代码，拿它来查不会得到这三份内容。

```bash
cuobjdump --list-elf ./vector_add
cuobjdump --list-ptx ./vector_add
cuobjdump --dump-ptx ./vector_add
cuobjdump --dump-sass ./vector_add
cuobjdump --dump-resource-usage ./vector_add
```

|先看哪一份输出|要找的证据|看到以后能下什么结论|
|---|---|---|
|`--list-elf`|与内核对应的`sm_80`和`sm_90`设备二进制|构建产物里装有两种架构的预编译代码|
|`--list-ptx`|嵌入的PTX条目|存在可以交给驱动再编译的材料|
|`--dump-ptx`|目标指令特性、内核入口、参数和指令|可以顺着虚拟寄存器追踪数据|
|`--dump-sass`|架构标题和包含`vector_add`的函数名|可以检查文件里现有的真实设备指令|
|`--dump-resource-usage`|分别记录各架构下该函数的寄存器和内存用量|获得静态资源信息，还没测到运行时间|

C++编译器常把参数类型等信息编码进符号名，所以内核前后可能夹着一串字母数字。先看架构标题，再找包含`vector_add`的函数，别拿主机侧的启动包装函数来比较。工具、运行时和链接方式也会影响文件中其他条目的数量，判断时只追这一个内核。

![同一个程序里的主机代码与多份设备代码](https://developer-blogs.nvidia.com/wp-content/uploads/2025/03/executable-prebuilt-binary-code-multiple-different-gpus-ptx.jpg)

NVIDIA开发者博客原图 · 同一个程序里的主机代码与多份设备代码　[看原图](https://developer-blogs.nvidia.com/wp-content/uploads/2025/03/executable-prebuilt-binary-code-multiple-different-gpus-ptx.jpg) · [出处](https://developer.nvidia.com/blog/understanding-ptx-the-assembly-language-of-cuda-gpu-computing/)

从图上方紫色框往下读。外框是一个可执行文件，里面有CPU机器码和一组设备代码。内框叫fatbin，即把多份设备代码打包在一起的容器。图里浅绿色的`COMPUTE_70 PTX`可以继续编译，三条深绿色记录已经分别面向特定架构。这是原图自己的版本组合。现在用上一节的三行选项替换它，看看自己文件里的每一项从何而来。

|`arch`给出的虚拟架构|`code`要求留下什么|为什么要留|
|---|---|---|
|`compute_80`|`sm_80`的cubin|A100可使用事先编好的设备机器码|
|`compute_90`|`sm_90`的cubin|H200也有专门编好的设备机器码|
|`compute_80`|`compute_80`的PTX|给兼容且能读懂该PTX版本的驱动保留再编译路径|

`compute_80`在这里描述编译时可以依赖的设备特性。它出现在命令行里，展开PTX时头部却可能看到`.target sm_80`。不能单凭这个拼写就说读到的是机器码，先确认自己正在看哪一类输出。

## 一行加法经过了几次翻译

把[编译驱动程序nvcc](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-compiler-driver-nvcc/index.html)看成安排各个编译步骤的入口。主机部分需要构造数组、解析参数、检查返回值。它会交给主机C++编译器处理。尖括号那行也需要生成主机代码，准备内核参数和启动配置。设备部分则要把每个线程做的计算翻译成GPU能执行的指令。

第一步可以生成PTX。它是一套虚拟指令集，能表达读线程号、整数乘加、比较、加载和浮点运算。虚拟寄存器方便描述值怎样传递。假如两个中间量的使用时间错开，后一个完全可以复用前一个曾经占据的位置。所以数PTX里有多少不同的寄存器名字，不能回答硬件要给线程留多少寄存器。

接下来，`ptxas`面向具体架构选择指令、分配寄存器、安排指令顺序，生成设备二进制cubin。反汇编看到的机器指令通常称作SASS。想把这两步单独拿出来检查，可以在本课目录另外生成一个中间文件和两份独立的设备文件。

```bash
nvcc -std=c++17 -O2 -lineinfo -arch=compute_80 -ptx vector_add.cu -o add80.ptx
nvcc -std=c++17 -O2 -lineinfo -arch=sm_80 -cubin vector_add.cu -o add80.cubin
nvcc -std=c++17 -O2 -lineinfo -arch=sm_90 -cubin vector_add.cu -o add90.cubin
nvdisasm add80.cubin
nvdisasm add90.cubin
```

这组命令重新编译源码，适合一边改参数一边研究。若要确认一份已经交付的程序到底带了什么，仍要以最前面拆解原文件的结果为准。尤其是现场只有一份旧程序、手边源码已经改过时，重新编出的文件不能替旧程序作证。

## 做一次能分清原因的对照实验

保留上一节的完整程序，再给它做一份只删去`sm_90`的对照版。两者都能使用PTX。这样即使在H200上看到相同的正常结果，也可以继续追问是哪条路径在工作。下面每次只在已分配的一张设备上运行，分别在两台服务器执行同一组命令。先确认当前测试环境没有额外设置强制或禁用JIT的开关。

```bash
nvcc -std=c++17 -O2 -lineinfo \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_80,code=compute_80 \
  vector_add.cu -o add_portable
```

确认对照版编译成功后再运行下面各行。JIT指即时编译。命令前面的变量只作用于这一次启动，下一次恢复原环境。最后一条在H200上预期会失败，单独运行并保留错误信息。

```bash
./vector_add
CUDA_DISABLE_PTX_JIT=1 ./vector_add
CUDA_FORCE_PTX_JIT=1 ./vector_add
./add_portable
CUDA_DISABLE_PTX_JIT=1 ./add_portable
```

|运行条件|A100预期|H200预期|
|---|---|---|
|完整版，正常运行|有`sm_80`可用|有`sm_90`可用|
|完整版，禁止PTX即时编译|预编译路径应能通过|预编译路径应能通过|
|完整版，强制PTX即时编译|验证PTX能否用于8.0|验证同一份PTX能否用于9.0|
|对照版，正常运行|可直接使用`sm_80`|需要兼容PTX和支持它的驱动|
|对照版，禁止PTX即时编译|仍有兼容的设备机器码|没有可用的设备代码，预期启动失败|

先假设工具链和驱动匹配，主机程序也能在当前机器上运行。A100和H200跨了计算能力的大版本，不能把面向8.0的cubin直接当作9.0的设备程序。H200的驱动可以为兼容PTX重新生成机器码。反过来，如果只留依赖9.0特性的PTX，8.0的设备不具备那些能力。另一个独立条件是驱动能否理解工具链生成的PTX版本。遇到不支持PTX版本的提示，先核对工具链和驱动，再看目标架构。

[Hopper兼容性指南](https://docs.nvidia.com/cuda/archive/12.9.1/hopper-compatibility-guide/index.html)建议用强制即时编译检查PTX路径，[编程指南](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html)还给出了禁用即时编译的方法。两次分开验证，可以判断每条路径能否独立工作。已经编译过的结果还可能被驱动缓存。单看哪次启动慢，无法分辨它花在上下文初始化、模块加载还是即时编译上。文件里没有`sm_90`的对照版，即使在H200执行成功，从原文件反汇编也读不到驱动临时生成的那份机器码。

## 盯住末尾两个相邻线程

回到完整版。在PyTorch课里，我们追过框架如何选择算子实现。这里根本没有调用PyTorch。CPU将三个设备指针和n作为参数提交，指定4块、每块256个线程。运行时与驱动让当前设备获得兼容代码。GPU此时仍要安排这些线程块在哪些流式多处理器上运行，哪些线程束可以发出下一条指令。**选好一份代码、提交一次启动、真正执行一次内存访问**，各自需要不同的证据。

先用`cuobjdump --dump-ptx`找到内核入口。下面给的是阅读线索，实际助记符、指令次序和有无跳转取决于编译器。遇到陌生缩写，可以在[PTX指令手册](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html)里查对应条目。

|先定位哪种动作|在PTX里可以找什么|第3块234号线程的值|
|---|---|---|
|取编号|`%ctaid.x`、`%ntid.x`、`%tid.x`|3、256、234|
|算下标|整数乘加，如`mad.lo.s32`或等价组合|3乘256加234，得到1002|
|决定能否继续|`setp`产生判断值，跳转或带条件的指令使用它|1002小于1003，可以访问|
|求地址|下标乘4并加上各自的基址|相对每个数组起点偏移4008字节|
|读入并相加|全局加载和单精度加法|读出1002和2005，算得3007|
|写回|全局存储|写入c起点后4008到4011这四个字节|

再把块内编号改成235。算出来的偏移是4012，已经等于整段字节数。即使编译器提前做了地址运算，这个线程也不能真的发起对应的越界读写。检查反汇编时沿比较结果往后追，看它是否让线程提前退出，或通过条件限制了内存指令。没有看到与源码一一对应的`if`，并不说明保护消失了。

最后一个线程束里还有11个有效位置。这些线程各自需要两份输入才能完成加法。如果其中一次加载的结果尚未返回，依赖它的加法就得等。调度器有机会选取其他已经就绪的线程束。只看到反汇编里有一条浮点加法，既推不出1003次加法用了几个周期，也推不出设备实际从显存搬了多少字节。缓存命中、相邻地址合并和剩余可运行的线程束都会影响观察结果。

## 全部答案正确，为什么还要检查越界

假设有人把保护条件从`i >= n`改成了`i > n`。我们只在纸面上推演这个错误，下面的工具命令仍作用于原版程序。235号线程会读取两个数组末尾之外的数据，还可能向第三个数组之外写出4字节。主机只拷回前1003个结果，恰好没检查那4字节。

![相邻分配之间没有留空时的地址范围](https://docs.nvidia.com/compute-sanitizer/_images/no-padding.png)

NVIDIA Compute Sanitizer手册原图 · 相邻分配之间没有留空时的地址范围　[看原图](https://docs.nvidia.com/compute-sanitizer/_images/no-padding.png) · [出处](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)

原图里每个灰色圆角框代表一次分配。按左闭右开区间读，第一段从十六进制2000开始，到3000之前结束。地址3000属于第二段。若有人拿第一段的起点加上整段长度，算出的指针正好落在第二段开头。从地址本身看，那里也有一段有效存储。没有足够的额外信息，检查工具就可能漏掉这类跨界访问。

![每次分配后额外留出32字节用于检查越界](https://docs.nvidia.com/compute-sanitizer/_images/padding.png)

NVIDIA Compute Sanitizer手册原图 · 每次分配后额外留出32字节用于检查越界　[看原图](https://docs.nvidia.com/compute-sanitizer/_images/padding.png) · [出处](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)

对照第二张图，第一段之后，第二段起点从3000移到了3020。十六进制20等于十进制32，新增的32字节是专门留给检查工具辨认越界的空隙。这样，刚才那次访问落在不可用区间里了。图里的地址只用来解释原理，分配器不保证本例的三个数组也恰好紧邻。

在测试设备上运行[Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)。第一条让memcheck在受支持的分配之后加128字节保护区，并检查泄漏。第二条在第一条无误后再运行，检查是否读取了未初始化的设备全局内存。先用`--help`确认本机工具支持这些选项。`-lineinfo`已经在编译阶段加入，可帮助工具把报告的位置对应回源码。

```bash
compute-sanitizer --help
compute-sanitizer --tool memcheck --padding 128 --leak-check full --error-exitcode 86 ./vector_add 1003
compute-sanitizer --tool initcheck --error-exitcode 86 ./vector_add 1003
```

|观察结果或疑问|优先看什么|还要补哪一种检查|
|---|---|---|
|报告非法读写|访问大小、块号、线程号和源码行|把报告里的编号代回地址公式|
|没有越界却读到未初始化的数据|用initcheck查输入覆盖范围|逐次核对拷贝的字节数和方向|
|输出漏了一段|看最早出错的下标和网格范围|本例预先清零，initcheck也可能完全正常|
|后续共享内存代码偶发错误|用racecheck查共享内存访问冲突|它不能证明全局数组只有一个写入者|
|后续块内线程在不同路径上同步|用synccheck查同步原语的使用|仍需手工核对控制流和参与线程|

`--error-exitcode 86`的用途很具体。假如应用自己返回成功，但工具发现错误，就让外层脚本也收到失败状态。应用原本就失败时，还要阅读应用本身的返回码和首条报错。保护区会额外消耗显存，检查也会改变运行开销，别把这次耗时拿来比较A100和H200。

收尾时，请在两台机器上分别回答三个问题。可执行文件给本机带了哪种设备代码？关掉即时编译还能否完成这1003项？最后一个线程束中，谁写了第4011号字节，谁必须停在访问之前？三个问题都能拿出证据后，再把同一组线程的地址放在一起，研究为什么有些读法会额外搬来一批用不到的数据。
