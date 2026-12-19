# Tensor Core怎样做矩阵乘，32个线程怎样写对256个数

你把上一节的矩阵乘改成了半精度输入。测试时让A和B全等于1，256个输出全是16。接着把B的布局从按行存改成按列存，重新编译，测试依然通过。这个结果能证明两种写法都对吗？

把一张写满1的表转置，得到的还是同一张表。错误藏在样本里。今天换一组用笔就能检查的数据，先预言一个写错布局的程序会得到什么，再写出一整个线程束共同执行的矩阵乘。

K03已经解释过输入舍入和Tensor Core的工作方式。这里固定输入为FP16、累加和输出为FP32，重点看CUDA代码怎样把数据交给硬件。PyTorch进阶课里那层`Linear(1, 1)`只有一个输入特征。这里另取16个特征和16个输出通道，专门练习一个完整矩阵块。不能据此断定原来的线性层也走这条路径。

## 一、让一格结果暴露三种读法

矩阵乘加的式子是`D = A × B + C`。A有M行K列，B有K行N列。C给每个输出提供初值，D是最终结果。这里M、N、K都取16，C全部为0。沿用从0开始的下标。

![一整个线程束协作计算十六阶矩阵乘加](https://developer.nvidia.com/blog/parallelforall/wp-content/uploads/2017/10/WMMA16x16x16.png)

NVIDIA开发者博客原图 · 一整个线程束协作计算十六阶矩阵乘加　[看原图](https://developer.nvidia.com/blog/parallelforall/wp-content/uploads/2017/10/WMMA16x16x16.png) · [出处](https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/)

先找紫色的B。图中第一个下标表示行，第二个下标表示列，下标直接从1跳到15，省略了中间很多项。算D[2,3]时，从青色A的第2行取16个数，分别乘紫色B第3列的16个数，求和后加绿色C[2,3]。图下方的精度标注给出了选择范围，这份代码取FP32累加。图里没有标哪个线程持有D[2,3]。

把B从左到右、从上到下写入0到255，`B[k,j] = 16k + j`。A的每一行只留两个非零项。在对角线上填2，往右一格填−1，最后一行的−1绕回第0列。你可以把A想成一组取数规则，每个结果等于本行B的两倍减去下一行B。这样能用两种独立办法验算，通用的三层循环算一遍，特制的取数规则再算一遍。

|要核对的位置|A选中了B的哪两行|用B的哪两个值|预期结果|
|---|---|---|---|
|D[0,0]|0和1|0、16|2×0−16＝−16|
|D[2,3]|2和3|35、51|2×35−51＝19|
|D[3,2]|3和4|50、66|2×50−66＝34|
|D[15,15]|15和0|255、15|2×255−15＝495|

现在故意把同一块B内存当成按列存。原本代表B[2,3]的地址偏移是2×16＋3。按列读却用了3×16＋2，取到50。下一项取到51。结果变成2×50−51＝49。若B读对了，却在最后按列写D，又按行查D[2,3]，你会读到D[3,2]的34。**19、49、34这三个数，是给同一个位置设计的排错线索。** 如果多处同时改错，单点可能碰巧正确，所以程序必须逐项检查。

## 二、一个线程束拿到什么

普通写法可以让一个线程算一格，局部变量`sum`从头加到尾。CUDA的线程束矩阵乘加接口简称WMMA。调用它时，32个线程共同持有输入和输出的一部分。CUDA把某个线程持有的那份表示叫作`fragment`。代码里每个线程都声明自己的变量，整个线程束一起才能完成这次运算。

![从共享内存取片段并在一个线程束内累加](https://developer.nvidia.com/blog/parallelforall/wp-content/uploads/2017/12/wmma-warp-tile-structure.png)

NVIDIA CUTLASS技术博客原图 · 从共享内存取片段并在一个线程束内累加　[看原图](https://developer.nvidia.com/blog/parallelforall/wp-content/uploads/2017/12/wmma-warp-tile-structure.png) · [出处](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/)

沿粉色竖条和黄色横条看，二者在右边组成绿色输出区域。右侧有四段粉色、两段黄色，可以配成八个绿色小块。固定一段粉色输入，和两段黄色输入分别相乘，就能为相邻两块贡献结果。这张CUTLASS原图展示了一种把多个小块交给同一线程束的办法。图的左侧还有共享内存暂存步骤。为了先检查最小的计算单元，本例只做其中一个小块，直接从全局内存加载，没有自己声明共享内存。

256个输出分给32个线程，平均每线程8个数。这个除法只告诉你平均数量。不能用`lane_id * 8 + t`推断第t个寄存器里的数对应哪一个矩阵位置。[CUDA编程指南的WMMA接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#warp-matrix-functions)允许硬件采用不同的片段映射。如果想给每一列加不同的偏置，初学时可以先按已知布局存回矩阵，再根据行列号加偏置。把片段跨不同编译架构直接传递也有风险，模块之间优先传带布局说明的普通缓冲区。

|代码位置|32个线程共同完成什么|写代码时要核对的事|
|---|---|---|
|`fragment`声明|确定A、B与累加器的用途|三个形状参数都按M、N、K顺序写|
|`fill_fragment`|让初始的C全为0|每次开始新输出块时清零，沿K续算时保留|
|`load_matrix_sync`|按布局读取一整块输入|同一线程束传同一首地址和步长|
|`mma_sync(acc, fa, fb, acc)`|将乘积加到旧的acc上并覆盖acc|最后一个参数给出原来的部分和|
|`store_matrix_sync`|把分散的结果排回矩阵|输出行主序由`mem_row_major`指定|

千万别把这五步包在`if (threadIdx.x == 0)`里。线程0单独执行不了整组的矩阵操作。名字里的`sync`要求组内线程到达同一个调用，不能用它等另一个线程束填完共享内存。若以后改成多个线程束一起搬数据，仍要安排块内同步，确保所有参与计算的数据都已写好。

## 三、先核地址，再启动一个线程束

传给`load_matrix_sync`的第三个参数叫主维步长。行主序时，它回答一个问题，从第一行的起点走到第二行的起点，要跨过多少个元素？例如在一张每行有64个元素的大矩阵里取一个16列宽的小块，步长仍然是64。传16会把第一行后面的数字当成下一行。

|对象|本例行步长|相邻两行相隔字节|CUDA 12.9.1接口约束|
|---|---|---|---|
|A、B输入|16个半精度数|32|步长是8个半精度元素的整数倍|
|D输出|16个单精度数|64|步长是4个单精度元素的整数倍|
|每个加载或存储的起点|单独核对地址|地址能被32整除|指针需要256位对齐|

这里每个缓冲区都从`cudaMalloc`返回的首地址开始。如果把半精度指针向右移动8个元素，起点向后移16字节，原先的32字节对齐就被破坏了。即便步长还是合法的16，也不能直接调用。步长、起点、可访问范围要逐一核对。例如末尾只剩9列，即使起点对齐，整块读取也可能访问别的行或超出分配范围。

下面是完整的`wmma.cu`。先找`one_tile`读计算，再看`main`怎样制造输入和检查输出。用普通C++编译时只运行CPU检查，使用`nvcc`才会包含GPU部分。

```cpp
// One 16x16x16 row-major product. c++ builds just the CPU layout test.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
namespace wm = nvcuda::wmma;
using Input = __half;
#else
using Input = float;  // All sample inputs are exactly representable in FP16.
#endif

constexpr int T = 16;
constexpr int Count = T*T;

#ifdef __CUDACC__
void check(cudaError_t err, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(err));
        std::exit(2);
    }
}
#define CHECK(call) check((call), __LINE__)

__global__ void one_tile(const Input* a, const Input* b, float* out) {
    wm::fragment<wm::matrix_a, T, T, T, Input, wm::row_major> fa;
    wm::fragment<wm::matrix_b, T, T, T, Input, wm::row_major> fb;
    wm::fragment<wm::accumulator, T, T, T, float> acc;
    wm::fill_fragment(acc, 0.0f);
    wm::load_matrix_sync(fa, a, T);
    wm::load_matrix_sync(fb, b, T);
    wm::mma_sync(acc, fa, fb, acc);
    wm::store_matrix_sync(out, acc, T, wm::mem_row_major);
}
#endif

int main() {
    Input a[Count], b[Count];
    float ref[Count], out[Count];
    for (int i = 0; i < T; ++i) {
        for (int j = 0; j < T; ++j) {
            a[i*T+j] = float(2*(j == i) - (j == (i+1)%T));
            b[i*T+j] = float(i*T+j);
        }
    }
    for (int i = 0; i < T; ++i) {
        for (int j = 0; j < T; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < T; ++k)
                sum += float(a[i*T+k]) * float(b[k*T+j]);
            ref[i*T+j] = sum;
            float exact = float(2*(i*T+j) - (((i+1)%T)*T+j));
            if (sum != exact) {
                std::fprintf(stderr, "CPU reference mismatch at %d,%d\n", i, j);
                return 1;
            }
        }
    }
#ifdef __CUDACC__
    Input *da, *db;
    float *dc;
    CHECK(cudaMalloc(&da, sizeof(a)));
    CHECK(cudaMalloc(&db, sizeof(b)));
    CHECK(cudaMalloc(&dc, sizeof(out)));
    CHECK(cudaMemcpy(da, a, sizeof(a), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(db, b, sizeof(b), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(dc, 0xff, sizeof(out)));  // Unwritten FP32 entries stay NaN.
    one_tile<<<1, 32>>>(da, db, dc);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(out, dc, sizeof(out), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(dc));
    CHECK(cudaFree(db));
    CHECK(cudaFree(da));
    const char* mode = "GPU WMMA";
#else
    for (int t = 0; t < Count; ++t) out[t] = ref[t];
    const char* mode = "CPU layout only";
#endif
    for (int t = 0; t < Count; ++t) {
        if (!std::isfinite(out[t]) || out[t] != ref[t]) {
            std::fprintf(stderr, "D[%d,%d]: got %g expected %g\n",
                         t/T, t%T, out[t], ref[t]);
            return 1;
        }
    }
    std::printf("%s: PASS 256  D[0,0]=%g D[2,3]=%g D[15,15]=%g\n",
                mode, out[0], out[2*T+3], out[Count-1]);
    return 0;
}
```

## 四、先排除样本错误，再查设备错误

在源码所在目录执行。没有CUDA环境时，第一组命令可以独立完成。检查输出中的模式名，避免把CPU检查记成GPU运行记录。

```bash
c++ -x c++ -std=c++17 -O2 wmma.cu -o wmma_cpu
./wmma_cpu
```

CPU检查的结果应为`CPU layout only: PASS 256 D[0,0]=-16 D[2,3]=19 D[15,15]=495`。它验证输入规则、三层循环和手算答案。CPU分支用浮点数存输入。这些整数都能被半精度准确表示，乘积和部分和也足够小，所以这个特例要求逐项相等。换成随机小数，要用实际交给GPU的半精度输入构造参考值，先查非有限数，再根据数据范围、累加长度和精度设绝对与相对容差。

在已分配单卡且工具链支持目标架构的环境里，按实际机器选一行编译。[NVIDIA计算能力表](https://developer.nvidia.com/cuda/gpus)可用于核对目标版本。两台服务器使用同一份源码，分别编译，运行本机生成的文件。

```bash
# A100
nvcc -std=c++17 -O2 -lineinfo -arch=sm_80 wmma.cu -o wmma_a100
./wmma_a100
```

换到H200的实验环境，按对应架构重新编译这份源码。

```bash
# H200
nvcc -std=c++17 -O2 -lineinfo -arch=sm_90 wmma.cu -o wmma_h200
./wmma_h200
```

成功时应看到`GPU WMMA: PASS 256`和相同的三个检查点。程序启动前把输出的每个字节填成全1，按FP32读是NaN。漏写的格子会在检查时暴露，哪怕那格的正确答案恰好是0。启动后的`cudaGetLastError`检查发射阶段可见的错误。`cudaDeviceSynchronize`等待设备完成，执行中出现的非法访问可能到这里才报告。

|观察到什么|先做哪一步|为什么先查这里|
|---|---|---|
|CPU通过，GPU报告某一格不符|记录首个失败坐标，用纸笔复算，必要时打印D[2,3]|程序遇首错即停，不保证先看到第2行|
|整个矩阵像转置了一样|单独核对存储时的布局与主机下标|读错B和写错D会产生不同结果|
|启动后报非法地址|检查起点对齐、步长、分配范围，再用内存检查器|合法步长不能保证最后一次访问有效|
|给每块增加到64线程后结果偶尔正确|恢复32线程，重新设计第二个线程束对应的输出坐标|现有代码没有按线程束偏移，两个线程束会争写同一块|

最后做一次安全的反例实验。另存副本，只把`matrix_b`声明中的`row_major`改成`col_major`，数据和步长保持原样。由于这里是完整正方形，两种布局都能在原缓冲区内合法读完。按列解释B时，程序应在D[0,0]报告得到−1、期望−16。你也能在返回前打印D[2,3]检查49。这个实验能说明为什么内存检查器没报错，计算却错了。

## 五、两台八卡机器各自要留下什么证据

先在八卡A100服务器和八卡H200服务器各取一张已分配的卡。记录编译器版本、目标架构、模式名、三个检查点与全量结果。在安装了CUDA二进制工具的机器上，可用`cuobjdump --dump-sass wmma_a100`查看A100程序的机器指令，H200换成对应文件。定位`one_tile`后再查矩阵指令。静态指令只能证明生成了什么，实际走过哪条路径还要看运行记录。H200支持更大范围的协作，这份代码依然只请求一个线程束。一个WMMA调用也可能被编译成多条机器指令。

按每个乘加计算两次浮点运算，这里总共只有2×16×16×16＝8192次。整个网格只发一个线程块，同一时刻至多用到一个SM。给它八张卡也不会自动扩大网格。若在每台服务器的八张卡上各启动一个独立进程，得到的是十六份相同输入的设备检查。要让一份大矩阵利用更多计算单元，先把输出分成很多互不重叠的块。下一节就把矩阵改成37行、53列，让最后一块故意装不满。
