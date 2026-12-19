# 用Triton实现分块矩阵乘，右下角只剩5行21列怎么办

一段分块矩阵乘，在32×32的例子上完全正确。换成37行、53列，第一行看着没问题，右下角却成了−0.765625。有人怀疑半精度误差。先别改精度。这个数恰好等于最后一轮的部分和，前16项很可能被丢掉了。

本节写一个可以逐步检查的Triton算子。A有37行29列，B有29行53列，C有37行53列。三个矩阵都按行连续存放。输入为FP16，做乘加的累加器和输出都是FP32。这里C表示最终输出，起始的部分和是0，等价于上一节把加数清零。

程序在本节同目录的[triton_gemm.py](triton_gemm.py)。这次沿用前面通用矩阵乘`gemm.cu`的输入生成规则，便于对照下标。与上一节那个专查转置的16阶样本分开。先拿一张纸，画出四个程序实例各自负责的坐标范围，再读代码会容易很多。

## 一、先给每块输出分配唯一的主人

用CUDA C++时，我们自己安排线程号、共享内存下标和同步位置。写Triton时，先写一个程序实例要处理的一整块数据，再指定启动多少个实例。编译器会安排块内工作怎样分给线程，部分数据存放在哪里。程序员仍然要保证每个实例的读写地址正确，也要负责检查不同实例是否争写同一位置。

![沿着共同维度分段更新同一个输出块](https://developer.nvidia.com/blog/parallelforall/wp-content/uploads/2017/12/fig-03-gemm-tile-structure.png)

NVIDIA CUTLASS技术博客原图 · 沿着共同维度分段更新同一个输出块　[看原图](https://developer.nvidia.com/blog/parallelforall/wp-content/uploads/2017/12/fig-03-gemm-tile-structure.png) · [出处](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/)

这张NVIDIA原图讲的是通用分块方法。先看右下方的绿色结果，再往左找粉色矩阵中的一段，往上找黄色矩阵中的一段。两段沿K轴的位置必须配对。粉色向右推进，黄色向下推进，绿色块的位置始终不变。图上的`BlockItemsY`和`BlockItemsX`分别对应这里的输出块行数和列数。不要从这张图推断Triton给某个线程分配了哪些寄存器。

设输出块高BM＝32、宽BN＝32，每次沿共同维度处理BK＝16项。要覆盖37行，需要向上取整得到2个行块。53列同样需要2个列块。网格就是`(2, 2)`。这里规定第0轴管行，第1轴管列，四个程序实例完全可以按不同顺序执行。

|实例坐标|试着覆盖的行与列|在C里实际写入的范围|有效个数|
|---|---|---|---|
|(0,0)|行0～31，列0～31|32行×32列|1024|
|(0,1)|行0～31，列32～63|32行×21列|672|
|(1,0)|行32～63，列0～31|5行×32列|160|
|(1,1)|行32～63，列32～63|5行×21列|105|

加起来正好1961。再找C[36,52]。它在实例(1,1)里，第4行、第20列，局部下标从0开始。把它放回整张矩阵，元素偏移是36×53＋52＝1960。存的是单精度数，所以字节偏移为7840。若错把块宽32当成整张表的步长，这格会写到1204，落在别的输出位置。程序未必崩溃，结果却会被破坏。

## 二、怎样让一条加法生成一整块地址

读到`tl.arange(0, TM)`时，先想成一排从0到31的整数。实例(1,1)给这一排都加上32，得到行号向量i。列号向量j也从32到63。处理第二轮时，k向量是16到31。

刚接触Triton的人容易把`i[:, None]`里的`None`当成空值。它实际是在增加一个长度为1的维度。i变成32行1列，k通过`k[None, :]`变成1行16列。两者相加时，每个行号都会配上全部16个k值。这叫广播。结果是32行16列的偏移量，一次描述A这一块的所有位置。

|这一轮要访问的对象|偏移表达式|算出的形状|哪个条件不成立时要屏蔽|
|---|---|---|---|
|A的左输入块|`i[:, None] * K + k[None, :]`|32×16|i小于M并且k小于K|
|B的右输入块|`k[:, None] * N + j[None, :]`|16×32|k小于K并且j小于N|
|C的输出块|`i[:, None] * N + j[None, :]`|32×32|i小于M并且j小于N|

拿A[36,28]代入，偏移是36×29＋28＝1072，这是A最后一项。若换成A[35,29]，偏移是1044，仍在整块内存里，却已经指向下一行A[36,0]。所以不能只检查线性下标有没有超过总元素数。矩阵的每个维度都要分别检查。

[Triton的加载接口](https://triton-lang.org/main/python-api/generated/triton.language.load.html)对所有掩码为假的位置跳过读取，`other=0.0`指定交给计算的替代值。直接省略`other`会让这些位置的值未定义。K维越界的项会参与有效输出的求和，即使写回的坐标正确，也得在加载阶段处理。M和N上的越界结果则在[写回接口](https://triton-lang.org/main/python-api/generated/triton.language.store.html)里直接跳过。写一个0到越界地址，同样是越界写。

## 三、在最后一格跟踪两轮累加

为了让输入可复现，A[i,k]取`((7i + 3k) 除以17的余数 − 8) ÷ 8`，B[k,j]取`((5k + 11j) 除以19的余数 − 9) ÷ 8`。这里下标非负。例如k＝16时，A[36,16]是3÷8，B[16,52]是−3÷8，这一项贡献−9÷64。

K＝29，每轮处理16个位置，向上取整后要做两轮。[tl.dot](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)接收两个输入块和一个累加器，算出这一轮的矩阵乘积，再加上此前的部分和。代码把返回值重新赋给acc。

|检查C[36,52]|实际参与计算的k|这一轮的贡献|acc中这格的数|
|---|---|---|---|
|循环前|还没读输入|0|0|
|第1轮|0～15|−173÷64|−2.703125|
|第2轮|16～28，另3项补0|−49÷64|−3.46875|
|写回后|无需再遍历K|没有新贡献|C[36,52]＝−3.46875|

如果把`tl.zeros`移到循环里面，或者每次只保留当前轮乘积，最终就会得到开头的−0.765625。若用整除计算循环次数，29整除16只有1轮，结果会停在−2.703125。这个差别提供了一个很实用的检查顺序，先查循环范围和新旧累加器，再去讨论数值精度。

## 四、把内核、核验和计时放到同一份程序里

下面是完整文件。先读`gemm_kernel`，再读`launch`里给出的网格和块形状。`TM`、`TN`、`TK`带有`tl.constexpr`，编译时就知道块尺寸，方便生成固定形状的向量和矩阵。`num_warps=4`指定这个程序实例使用四个线程束。一个实例负责1024个输出位置，编译器可以让每个线程持有多个位置。

```python
"""One GPU, row-major A[M,K] and B[K,N] in FP16, C[M,N] in FP32."""
import argparse

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

BM, BN, BK = 32, 32, 16

if triton is not None:
    @triton.jit
    def gemm_kernel(A, B, C, M, N, K,
                    TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr):
        i = tl.program_id(0) * TM + tl.arange(0, TM)
        j = tl.program_id(1) * TN + tl.arange(0, TN)
        acc = tl.zeros((TM, TN), dtype=tl.float32)
        for block in range(0, tl.cdiv(K, TK)):
            k = block * TK + tl.arange(0, TK)
            a = tl.load(A + i[:, None] * K + k[None, :],
                        mask=(i[:, None] < M) & (k[None, :] < K), other=0.0)
            b = tl.load(B + k[:, None] * N + j[None, :],
                        mask=(k[:, None] < K) & (j[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc)
        tl.store(C + i[:, None] * N + j[None, :], acc,
                 mask=(i[:, None] < M) & (j[None, :] < N))

def inputs(m, n, k):
    i = torch.arange(m)[:, None]
    j = torch.arange(n)[None, :]
    p = torch.arange(k)
    a = ((7 * i + 3 * p[None, :]) % 17 - 8) / 8
    b = ((5 * p[:, None] + 11 * j) % 19 - 9) / 8
    return a.half().contiguous(), b.half().contiguous()

def cpu_tiles(a, b):
    m, k = a.shape
    n = b.shape[1]
    c = torch.full((m, n), float("nan"), dtype=torch.float32)
    for i in range(0, m, BM):
        for j in range(0, n, BN):
            acc = torch.zeros((BM, BN), dtype=torch.float32)
            for p in range(0, k, BK):
                rows, cols, q = min(m-i, BM), min(n-j, BN), min(k-p, BK)
                x = torch.zeros((BM, BK), dtype=torch.float32)
                y = torch.zeros((BK, BN), dtype=torch.float32)
                x[:rows, :q] = a[i:i+rows, p:p+q]
                y[:q, :cols] = b[p:p+q, j:j+cols]
                acc += x @ y
            c[i:i+rows, j:j+cols] = acc[:rows, :cols]
    return c

def verify(c, ref, mode):
    got = c.cpu()
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    print(mode, "PASS", got.numel(), "first", got[0, 0].item(),
          "last", got[-1, -1].item())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dims", type=int, nargs="*", metavar="DIM")
    parser.add_argument("--cpu", action="store_true", help="check tiling only")
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()
    dims = args.dims or [37, 53, 29]
    if len(dims) != 3 or not all(1 <= d <= 4096 for d in dims):
        parser.error("supply M N K, each in [1, 4096]")
    if args.iters < 1:
        parser.error("--iters must be positive")
    if not args.cpu and (triton is None or not torch.cuda.is_available()):
        parser.error("need Triton and CUDA, or select --cpu for a CPU layout check")
    m, n, k = dims
    a, b = inputs(m, n, k)
    ref = a.float() @ b.float()  # CPU reference from the actual half inputs.
    print("M N K", *dims, "tiles", BM, BN, BK, "torch", torch.__version__)
    if args.cpu:
        verify(cpu_tiles(a, b), ref, "CPU tiles only")
        return

    a, b = a.cuda(), b.cuda()
    c = torch.full((m, n), float("nan"), device="cuda", dtype=torch.float32)
    grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))

    def launch():
        gemm_kernel[grid](a, b, c, m, n, k, BM, BN, BK, num_warps=4)

    launch()
    verify(c, ref, "GPU Triton")
    print(torch.cuda.get_device_name(), "CUDA", torch.version.cuda,
          "Triton", triton.__version__, "grid", grid)
    for _ in range(10):
        launch()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(args.iters):
        launch()
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end) / args.iters
    print("iterations", args.iters, "mean_ms", ms)
    verify(c, ref, "GPU after timing")

if __name__ == "__main__":
    main()
```

检查时有两条相互独立的计算路线。参考值先把已经量化的输入转回FP32，在CPU上一次乘完。`--cpu`分支把同样的矩阵切开，每轮显式补零，算完只复制有效部分。它能核对分块规则和边角数值，不能验证Triton装载、代码生成或GPU的实际访存。选择GPU分支时，脚本会检查Triton和CUDA是否可用，不可用就报告原因。

这里要求逐项相等有特殊依据。输入全是八分之一的整数倍，单项乘积的绝对值至多72÷64。程序把K限制在4096以内，所有部分和按六十四分之一计，分子绝对值都不会超过294912，FP32足以准确表示这些数。这让漏项和错位很显眼。切换到真实模型数据时，要另外评估参考精度、误差分布和容差，不能直接照搬这组零容差设置。

## 五、把一次失败缩到最小形状

在本节源码目录运行。位置参数依次为M、N、K，省略时采用37、53、29。普通电脑有PyTorch就能执行以下CPU练习。先看最后一项，再看全量比较是否通过。

```bash
python3 triton_gemm.py --cpu
python3 triton_gemm.py 32 32 16 --cpu
python3 triton_gemm.py 37 53 16 --cpu
python3 triton_gemm.py 37 53 17 --cpu
```

|输入尺寸M、N、K|增加了哪种难度|CPU参考值的最后一项|
|---|---|---|
|32、32、16|一块恰好装满|−0.671875|
|37、53、16|增加输出边界，K没有余数|−2.703125|
|37、53、17|多开一轮，只多一项|−2.84375|
|37、53、29|第2轮有13个有效项|−3.46875|

第2行到第3行只增加k＝16这一项。把−2.703125减去9÷64，正好得到−2.84375。若前两行通过，第三行开始失败，先检查K循环和补零。若尺寸全都整齐时仍失败，回到行列步长、输入顺序和累加器类型。只测方阵很难发现M和N互换的问题，最好再试一次63、65、19，让行块数和列块数也不一样。

## 六、A100与H200怎样做一次能解释的比较

在两台八卡服务器上分别申请一张空闲测试卡，保留作业给出的可见设备设置。在相同的PyTorch和Triton环境中，先运行小尺寸，确认每个输出一致，再扩大到有足够多独立输出块的尺寸。下面给的是实验命令，不包含机器实测耗时。

```bash
python3 triton_gemm.py
python3 triton_gemm.py 63 65 19
python3 triton_gemm.py 1024 1024 1024 --iters 100
```

默认例只有4个程序实例。四块合计的矩形范围相当于64×64个输出位置，每个位置按32项考虑。有用的乘加只占37×53×29÷(64×64×32)，约43.4%。这个比例是分块几何上的有效份额，无法直接当作GPU利用率或实际指令占比。换到1024立方的例子，网格变成32×32，共1024个实例，三个维度都没有余数。这次同时改变了问题规模和边界比例。若想单独研究边界，可在固定块配置下比较1024和1025行，再检查网格多了几块。

首次调用可能触发编译，脚本先调用一次并拷回结果核验，再预热10轮。两个[CUDA事件](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.Event.html)夹住重复发射的区间，等待结束事件完成，再用总毫秒数除以次数。这个区间不计输入上传、参考计算和结果回传。如果主机提交太慢，设备等待下一次发射的空隙也可能落在区间内。它回答的是连续发射时每次平均隔多久，单个内核持续几微秒则要回到时间线确认。

|记录项|两台机器分别记录|用来排除什么误判|
|---|---|---|
|执行环境|实际卡型、驱动、框架和编译器版本|把环境差异混进硬件比较|
|数值证据|形状、首尾值、计时前后全量检查|只看到速度，没发现写错地址|
|任务规模|块尺寸、网格、每实例线程束数|仅有4个实例时就给整张卡排名|
|时间与负载|多次运行的均值、当时是否共享GPU|把邻近作业干扰解释成算子退化|

## 七、为什么把输出块重新编号也可能变快

![计算九个输出块时两种编号方式需要的输入块](https://triton-lang.org/main/_images/grouped_vs_row_major_ordering.png)

Triton矩阵乘教程原图 · 计算九个输出块时两种编号方式需要的输入块　[看原图](https://triton-lang.org/main/_images/grouped_vs_row_major_ordering.png) · [出处](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)

这张[Triton官方教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)的图换成了更大的问题。每一小格都代表一个块。先看右上角C，编号0到8占据同一行。要准备这九块，需要A的一行共9块，B的九列共81块，合计90个不同输入块。再看右下角，编号0到8挤进3×3区域，只涉及A的三行和B的三列，合计27＋27＝54块。

两个方案算一样多的输出。第二种让编号相近的实例更可能在短时间内需要同一份输入，增加从二级缓存重用数据的机会。图里的90和54统计的是这组选定输出涉及的不同输入块，不代表实际显存读请求数。GPU调度也不保证按编号依次执行。先用本节简单的二维网格把结果做对，再比较分组编号时的缓存命中率和实际传输字节，才知道这项改动在A100和H200上各自值不值得。

最后把这段程序想成一个后端任务。每个实例负责一块互不重叠的输出，全部K项由同一个实例收齐。这是它不需要跨实例同步就能正确写回的原因。若把K也拆给不同实例，两个实例可能同时写同一格，必须另行合并部分和。将来把任务分到两台八卡服务器时，也要先回答同一个问题，哪几份结果能直接拼接，哪几份必须相加。
