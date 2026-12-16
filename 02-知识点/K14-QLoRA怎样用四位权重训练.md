# K14 QLoRA｜四位权重怎样参与训练，为什么合并后又分错了工单？

“发票抬头写错了。”正确的队列是B。把模型压成4位，它改选了A。挂上刚训练的适配器，模型又选对了B。为了方便部署，你把适配器合进权重，重新压成4位。它竟然又选了A。

这四次输入完全相同。就算没有随机采样，程序也可能给出这四个结果。我们会用一行权重把它算出来，再去看8卡A100和8卡H200上的微调任务到底该量什么。

先确认两件事。[工单的监督微调](K14.md)决定哪些位置算损失，这里仍监督类别和结束标记。[LoRA](K14-LoRA和QLoRA.md)决定改哪些参数。QLoRA进一步把冻结的基础权重压缩保存，训练时仍然更新浮点的适配器。三者可以出现在同一次训练里。

## 一、四个位怎么装下小数

假设某个线性层的一行有64个权重。为了让每一步都能手算，只有前四个非零。下面的x代表模型从工单里算出的特征，后60个位置也全为0。

```text
原始权重 w = [0.8, -0.6, 0.2, -0.3, 0, ...]
输入特征 x = [1,    1,   0,    0.75, 0, ...]
```

把A的分数记成z，B的分数设为0。两个分数中谁大就选谁。计算原始点积，`z = 0.8 − 0.6 + 0 − 0.3 × 0.75 = −0.025`，所以选B。这是故意构造的二分类例子，真实语言模型还要比较词表中的其他词元。

4位只能表达16种编号。要表示−0.6这样的权重，可以给16个编号各指定一个小数，把这张对照表称为码本。整块权重再共用一个数，记录这一块本来的大小，称为缩放因子。查表后乘以缩放因子，就能得到原数的近似值。

### 为什么零附近挤得更密

如果一块权重的大部分值挤在0附近，只有少量值靠近两端，等间隔放置16个数，会让许多常见的小权重挤到同一个编号上。[QLoRA论文第3节](https://arxiv.org/pdf/2305.14314#page=4)讨论的NormalFloat 4，简称NF4，以近似正态分布为出发点，在中间放更多代表值。

想象把正态分布曲线下的面积分成近似相等的几份。在中间，曲线高，横向走很短就能覆盖一份面积。在两端，曲线低，要走更远。输入累计面积，反查横轴坐标，这个操作叫求分位数。

沿[bitsandbytes 0.45.5生成代表值的思路](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/bitsandbytes/functional.py#L291-L317)算第一个正数。标准正态分布一半面积在0左边。从0.5到0.9677083分8段，第一个点在0.5584635375。反查坐标约为0.1471，最外一点约为1.8481。两者相除得到约0.07958。负半边留7个非零位置，再给0一个位置。实际[CUDA码本](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/csrc/kernels.cu#L25)按编号从0排到15，保留六位小数如下。

```text
 0   -1.000000       8    0.079580
 1   -0.696193       9    0.160930
 2   -0.525073      10    0.246112
 3   -0.394917      11    0.337915
 4   -0.284441      12    0.440710
 5   -0.184773      13    0.562617
 6   -0.091050      14    0.722957
 7    0.000000      15    1.000000
```

**编号7才对应0。** 若一块的缩放因子为0.8，把两个原本为0的位置都写成编号0，解码后这两个权重就变成了−0.8。另一个容易误解的地方是，实际权重经分块和缩放后未必呈标准正态分布，16个编号的使用次数也不会刚好相等。

### 把四个权重装进两个字节

按[分块量化内核](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/csrc/kernels.cu#L536-L585)，先取64个权重中绝对值最大的一个，本例得到0.8。用每个权重除以0.8，把整块压到−1与1之间，再选最近的代表值。此处暂不压缩缩放因子。

|原始权重|除以0.8|编号与代表值|乘回0.8|
|---|---|---|---|
|0.8|1|15，对应1|0.8|
|−0.6|−0.75|1，对应−0.696193|−0.556954|
|0.2|0.25|10，对应0.246112|0.196890|
|−0.3|−0.375|3，对应−0.394917|−0.315934|

以−0.75为例。它与−0.696193相距约0.054，与−1相距0.25，所以选编号1。实现里可以事先算出相邻代表值的中点，用[一系列大小判断](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/csrc/kernels.cu#L171-L222)找到编号，不必每个权重都做16次距离计算。

每个字节8位，恰好能装两个编号。这个版本把第一个编号放高四位，第二个放低四位。15和1拼成二进制的`11110001`，十六进制写作`F1`。10和3拼成`A3`。余下60个0需要30字节，都是`77`。拿到整块32字节、码本和0.8，才知道这些编号对应哪些权重。

用解码后的行再算一次，`0.8 − 0.556954 − 0.315934 × 0.75 ≈ 0.006095`。A的分数从负变正，第一次误判出现了。第二个权重的变化贡献约+0.043046，第四个贡献约−0.011951。两项相加超过原来的0.025差距。第三个权重虽然也有误差，但这张工单在那个位置的输入为0，对结果没有影响。

**换个条件。** 若同一块里一个原为0的权重变成8，对应输入仍为0。这个位置本身不贡献点积，整块尺度却变成了8。原来的0.2除以8等于0.025，落到0和0.079580的中点左侧，直接量化为0。分块把大值的影响限制在同一块内。块越小，往往能减轻这种影响，但要保存的缩放因子也越多。

## 二、梯度为什么不需要穿过“挑编号”这一步

把解码得到的近似矩阵记作Ŵ。符号上方的小帽子提醒我们，原来的一部分精度已经丢了。普通LoRA与QLoRA都给基础层加一条可训练的路径。这里先不考虑偏置和随机丢弃。

```text
输入 x ── 用冻结的 Ŵ 做矩阵乘法 ──┐
                                    相加 → 输出 → 损失
输入 x ── 乘 A → 乘 B → 乘 s ─────┘
```

挑离散编号发生在准备冻结权重时。这次优化只问两个问题。输入变化一点，损失会变多少？适配器A、B变化一点，损失会变多少？两问都可以把Ŵ看成一个给定的矩阵。基础层对输入仍是线性变换，所以能计算输入梯度。如果要直接改变四位编号，这套推导就不够了。

### 用一次反向把工单改回B

让适配器只改第一个位置。把A缩成一行a，首元素为1，其他全为0。B只有一个数b，初始化为0。缩放s取1。类别名A、B与矩阵名恰好同名，以下用小写表示适配器参数。

- 原先A类的分数是0.006095。新增路径先算`h = a x = 1`，再加`b × h`。首轮b为0，分数不变。
- 正确类别为B。对分数为z和0的二分类，A的概率为`p = 1 ÷ (1 + exp(−z))`。B的负对数损失为`log(1 + exp(z))`，对z求导恰好是p。代入得到约0.501524。
- b每增加一点，z会增加h倍，所以b的梯度为`p × h`。用学习率0.06做一次最简单的梯度下降，得到`b ≈ −0.030091`。a的梯度为`p × b × x`，使用更新前的b，因此本次为0。
- 新的A类分数约为`0.006095 − 0.030091 = −0.023996`，选回B。冻结的两个字节仍是F1和A3。

再看输入的第一格。更新前，输入第一格增加一点，分数就增加0.8倍。损失对这一格的梯度约为`0.501524 × 0.8 = 0.401219`。即使b为0，前一层也能收到这份来自冻结路径的梯度。若把基础分支整段包进`no_grad()`，前一层就会少收到这一项。

换成更大的矩阵，令g表示后面传回来的输出梯度，x和g按列向量写，T表示转置。反向先把输出误差传给两条分支，再在输入处相加。

```text
h = A x
对 B 的梯度 = s g hᵀ
对 A 的梯度 = s (Bᵀ g) xᵀ
对 x 的梯度 = Ŵᵀ g + s Aᵀ (Bᵀ g)
```

若输入来自更早的可训练层，最后一行决定那一层会学到什么。若整段前缀都冻结且输入无需梯度，框架可省掉不需要的反向计算。冻结权重节省它自己的梯度和优化器状态，但未必能省掉激活。

### 从四位存储走到实际乘法

在bitsandbytes 0.45.5里，沿[Linear4bit的前向](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/bitsandbytes/nn/modules.py#L467-L484)跟进[MatMul4Bit](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/bitsandbytes/autograd/_functions.py#L460-L495)。这条训练路径把压缩权重还原为浮点张量，按计算输入的精度做线性变换。反向需要输入梯度时，再解码权重参与乘法。源码里的A指算子输入，B指打包权重，和上面的两张LoRA矩阵含义不同。

这解释了三件事。显存里长期保留的可以是4位编号，乘法输入可以用BF16，适配器和Adam的状态又可以用FP32。解码会产生临时开销，压缩权重不能直接推出训练加速倍数。不同版本、推理单词元路径和融合内核可能采用另一种实现，核对时要看训练真正运行的算子。

## 三、为什么把适配器合进去又错了

先用足够高的精度把改动加到解码后的权重上。第一项从0.8变为0.769909，其余不变。此时点积仍约−0.023996。若要求产物继续用同一种4位格式保存，就要给修改后的整块重新选尺度和编号。

这次尺度从0.8变为0.769909。四个编号碰巧依旧是15、1、10、3。但第二项变成约−0.536005，第四项变成约−0.304050。新的点积为`0.769909 − 0.536005 − 0.304050 × 0.75 ≈ 0.005866`，再次选A。

**只动了第一个权重，另外三个解码值也变了。** 同一块共用一个尺度。即使权重编号的文件片段逐字节一致，尺度变了，矩阵也会变。可对照[PEFT合并4位层的实现](https://github.com/huggingface/peft/blob/3c7b6e7f0252cb18386d86b056a9b100a8160792/src/peft/tuners/lora/bnb.py#L348-L389)，其中先解码、相加，再构造新的4位权重。检查有限值能发现无穷大或无效数，不能保证分类结果不变。

### 在普通电脑重现四次选择

下面只用Python 3.9以上版本的标准库。按分位数生成近似码本，使用双精度演算，先隔离单次NF4舍入。它没有调用任何GPU内核，也没加入下一节的双重量化。先猜最后一行编号，再运行。

```python
from math import exp
from statistics import NormalDist

inv = NormalDist().inv_cdf
end = 0.9677083

def level(i, n):
    return inv(0.5 + (end - 0.5) * i / n) / inv(end)

table = [-level(i, 7) for i in range(7, 0, -1)]
table += [level(i, 8) for i in range(9)]

def nf4(w):
    scale = max(map(abs, w))
    if scale == 0:
        return [7] * len(w), [0.] * len(w)
    ids = [min(range(16), key=lambda i: abs(t/scale - table[i]))
           for t in w]
    return ids, [scale * table[i] for i in ids]

x = [1., 1., 0., .75] + [0.] * 60
w = [.8, -.6, .2, -.3] + [0.] * 60

def score(row):
    return sum(t * u for t, u in zip(row, x))

ids, base = nf4(w)
b = -0.06 / (1 + exp(-score(base)))
merged = [base[0] + b] + base[1:]
ids2, packed_again = nf4(merged)
assert ids == ids2 and ids[:4] == [15, 1, 10, 3]
for row in (w, base, merged, packed_again):
    z = score(row)
    print(round(z, 6), "A" if z > 0 else "B")
print(ids2[:4], round(max(map(abs, merged)), 6))
```

应依次得到−0.025选B、0.006095选A、−0.023996选B、0.005866选A。最后的尺度约0.769909。试把特征里0.75改成1再运行。此时原始点积为−0.1，第一次量化后的点积约−0.072888，两者都选B。量化是否改变决定，还要看这条输入离分类边界有多远。

2026年12月16日用本机PyTorch 1.12.1的CPU自动求导单独复核。将上面解码的权重当成常量，首轮b的梯度约0.501524，a的各项梯度为0，输入第一格的梯度约0.401219。这里验证了求导和算术，没有执行GPU量化内核。

还有一种发布方式，把同一个适配器加到量化前的原始浮点权重。这时原来的−0.025再减0.030091，得到−0.055091。它也选B，但分数不同。适配器学习期间配合的是解码后的基础模型，部分改动可能恰好补偿了量化误差。更换基础精度后，需要单独评估。

## 四、双重量化压的是哪些字节

上例里64个权重用32字节存编号。若每块的尺度用一个FP32数，还要4字节，一共36字节。摊到一个权重是`36 × 8 ÷ 64 = 4.5`位。走到几十亿个参数，额外的0.5位也值得仔细计算。

假设一张矩阵里恰好有256块，每块64个数。先看一个局部变化。如果三个块的尺度为0.8、0.9、1.0，平均值为0.9。减掉平均值后得到−0.1、0和0.1。接下来可以用一套更小的编码表示偏差，解码时再把0.9加回去。真正的操作先按该权重张量的**全部一级尺度**求平均，再将中心化后的尺度按每256个分组量化。

按[压缩尺度的实现](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/bitsandbytes/functional.py#L1248-L1262)，每个一级尺度用8位记录偏差的编号，每256个编号再共用一个FP32尺度。这个版本的[第二级量化](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/bitsandbytes/functional.py#L890-L902)使用动态码本与无符号字节存储。不能看见“8位”就断定用了某一种硬件FP8格式。

|单个完整二级分组|未压缩一级尺度|压缩一级尺度|
|---|---|---|
|16384个权重的编号|8192字节|8192字节|
|256个一级尺度|1024字节|256字节|
|二级尺度|0字节|4字节|
|以上合计|9216字节|8452字节|

每个权重的主要开销变成`4 + 8 ÷ 64 + 32 ÷ (64 × 256) = 4.126953125`位，比4.5少约0.373位。这只是[论文中的主体估算](https://arxiv.org/pdf/2305.14314#page=5)，尚未摊入每张矩阵的均值、码本、形状和不满一组的尾部。小矩阵尤其不能直接套这个比例。

解码时先恢复偏差再加回均值，得到近似的第一级尺度，最后乘以NF4代表值。假如0.8被恢复成0.79，编号15对应的值就从0.8变成0.79。整块共享这次变化。双重量化减少的是尺度存储，可能带来额外误差。

## 五、0.5B模型真的只占0.230GiB吗

回到[八卡工单实验](../03-经典框架与实战/八卡模型微调.md)。用[固定的Qwen2.5-0.5B-Instruct配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json)算一次。上一章得到的0.230GiB是假设494032768个参数全部只存4位。实际先查哪些模块被替换。

### 哪些矩阵进了四位路径

本例只把24层中的七个线性投影权重量化。查[注意力投影](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py#L147-L150)和[前馈层](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py#L53-L55)，输入隐藏宽度896，键和值的输出宽度为128，前馈中间宽度4864。

1. 每层注意力有两张896×896和两张128×896的矩阵。24层共有44040192个元素。
2. 每层前馈有三张相同元素数的矩阵。24层共有`24 × 3 × 4864 × 896 = 313786368`个元素。
3. 两项加起来是357826560个数，各矩阵都能按16384个数整分。按双重量化的主体公式，4位编号占170.625MiB，两级尺度约5.415MiB，共176.04MiB。

这里的“七个投影量化”与“只在查询和值投影上训练LoRA”可以同时成立。前者决定哪里保存4位权重，后者决定哪里添加可训练分支。

### 为什么最大的一笔反而来自没量化的部分

输入嵌入矩阵有151936行、每行896个数，共136134656个。这个模型的输入嵌入与输出头共享权重，按一份算。加上归一化参数和偏置71552个，还剩136206208个参数没有压成4位。可以拿总数减去前面的投影数复核。

[Transformers替换线性层](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/integrations/bitsandbytes.py#L168-L217)有排除项。随后[PEFT 0.15.2的训练准备函数](https://github.com/huggingface/peft/blob/3c7b6e7f0252cb18386d86b056a9b100a8160792/src/peft/utils/other.py#L125-L141)在这里会冻结已有参数，再把非Params4bit的FP16和BF16参数转成FP32。于是剩余部分原本按2字节约259.79MiB，按4字节就要519.59MiB。只记加载模型之后、调用准备函数之前的数，会漏掉这次变化。

再按秩8只训练`q_proj`和`v_proj`，共540672个参数。假设适配器权重、梯度、Adam两份矩各占4字节，共8.25MiB。以下只加这几笔，供核对运行时各部分是否合理。

|同一份工单模型|基础投影与其他参数|适配器训练状态|合计|
|---|---|---|---|
|BF16基础模型加LoRA|全部基础参数约942.29MiB|8.25MiB|约950.54MiB|
|NF4双重量化加LoRA|投影约176.04MiB，其他按FP32约519.59MiB|8.25MiB|约703.88MiB|

本例只相差约246.67MiB。嵌入占比、共享方式和训练准备时的精度都会改变比例。两行没有加入完整码本、激活、临时反量化张量、词表分数、通信缓冲和分配器开销。**这个表不能用来承诺显存峰值。**

### 分页优化器为什么可能一点效果也没有

标准AdamW通常为每个需要更新的位置保存两份矩。分页优化器可以把部分状态放在由统一内存管理的区域里，在显存紧张时让部分页面迁移到主机，更新时再调回。这样有机会应对偶发峰值，代价是设备和主机之间的搬运。持续来回迁移还可能让每一步都在等待。它和压缩基础权重是两个独立选择。

还有个能在本课查清的限制。[bitsandbytes 0.45.5分配状态缓冲时](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/bitsandbytes/optim/optimizer.py#L326-L344)，单个参数张量少于100000个元素会走普通分配。注意它比较的是单张量大小。本例按独立LoRA矩阵交给优化器，最大的也只有`896 × 8 = 7168`个元素。即使所有可训练参数相加超过50万，改成该版本的分页优化器，也触发不了这些矩阵的分页分配。若先展平了参数，重新看优化器实际接收的形状。

## 六、用一张获分配的卡核对这些假设

先把[两台机器的设备条件](K03-第一次读八卡服务器.md)分别记下来。下面的可选片段用于检查单卡加载、一次反向和可训练范围，不更新参数、不写权重。需要已有兼容的CUDA版PyTorch、Accelerate、Transformers 4.51.3、PEFT 0.15.2和bitsandbytes 0.45.5。使用调度器分配的独立测试环境，进程只看见一张A100或H200。显存或环境不满足时保留纸面结论。

从项目的[本地实验目录](实验/)进入Python，使用已核实的本地模型绝对路径作为环境变量`MODEL_DIR`。代码借用[原LoRA实验](实验/finetune.py)的快照校验、工单和分词函数。先验证基础模型，再准备量化训练，最后挂适配器。如果把准备函数放在挂适配器之后，它也会冻结刚加的参数。

```python
import os
from pathlib import Path
import torch
import bitsandbytes as bnb
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from finetune import verify_snapshot, dataset, encode

root = Path(os.environ["MODEL_DIR"])
assert root.is_absolute() and torch.cuda.device_count() == 1
assert any(g in torch.cuda.get_device_name(0) for g in ("A100", "H200"))
assert torch.cuda.is_bf16_supported()
verify_snapshot(root)
torch.manual_seed(42)
local = dict(local_files_only=True, trust_remote_code=False)
tok = AutoTokenizer.from_pretrained(root, **local)
quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
base = AutoModelForCausalLM.from_pretrained(
    root, **local, use_safetensors=True, torch_dtype=torch.bfloat16,
    quantization_config=quant, device_map={"": 0}, attn_implementation="eager",
)
base.config.use_cache = False
layers = [m for m in base.modules() if isinstance(m, bnb.nn.Linear4bit)]
assert len(layers) == 24 * 7
assert all(m.weight.quant_state.quant_type == "nf4" for m in layers)
assert all(m.weight.quant_state.nested for m in layers)
print("before", base.get_input_embeddings().weight.dtype)
base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
print("after", base.get_input_embeddings().weight.dtype)
model = get_peft_model(base, LoraConfig(
    task_type="CAUSAL_LM", r=8, lora_alpha=16, bias="none",
    lora_dropout=0.0, target_modules=["q_proj", "v_proj"],
))
live = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
assert sum(p.numel() for _, p in live) == 540672
assert all("lora_" in n for n, _ in live)
rows = [encode(tok, msg, label)[2] for _, msg, label in dataset()["train"][:2]]
ids, mask, labels = [torch.tensor(v, device="cuda:0") for v in zip(*rows)]
assert (labels[:, 1:] != -100).sum().item() == 4
model.train()
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
assert torch.isfinite(loss)
loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in live)
assert all(m.weight.grad is None for m in layers)
print("loss", loss.item(), "compute", layers[0].compute_dtype)
print("largest", max(p.numel() for _, p in live))
print("B norm", max(p.grad.float().norm().item()
                    for n, p in live if "lora_B" in n))
```

运行后先看168个量化层和540672个训练参数是否通过检查。若偏离，先按名称查哪些层被排除了，哪些层又增加了适配器。接着看嵌入精度、实际计算精度与最大张量长度。最后确认B矩阵中至少有一个得到了非零梯度。若全部为零，先查目标、梯度记录和挂载位置，再换第二个微批复核。标准初始化时A的任务梯度为0，和梯度根本不存在是两回事。

如果配置里写着BF16，第一层打印的却是FP32，先看它实际收到的输入。[这个版本的精度选择逻辑](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/bitsandbytes/nn/modules.py#L436-L441)会在首次前向遇到FP32或BF16输入时，将该层的计算精度属性设为输入精度。外部的自动混合精度还会影响具体算子。要确认矩阵乘法最终用什么类型，需结合算子记录，不能只看配置项或属性。

这次反向只用了两条样本，没有创建优化器，当然也没有分配Adam的两份矩。观察完整训练峰值还要按阶段测量。不要将这个诊断片段的损失当作八卡结果。

## 七、8卡A100与8卡H200怎样公平比较

第一轮在每台机器上独立完成单卡对照。用相同的预训练快照、分词模板、工单划分、秩、目标层、学习率、步数与随机种子。实际比较时记下准备后的参数精度。若BF16基线保留BF16嵌入，而QLoRA的嵌入升为FP32，这一轮量的是两套配置的整体差异。想进一步归因，就另做一轮，把非量化部分的精度、激活重算和自动混合精度也对齐。

|先后顺序|对照对象|能回答的问题|
|---|---|---|
|1|原始基础模型与量化基础模型，都不挂适配器|同一批工单有哪些只因加载路径改变就翻转了|
|2|量化基础模型与刚初始化的QLoRA|零增量是否保持了同一份基础输出|
|3|相同训练预算的LoRA与QLoRA|各自改善了哪些样本，哪些样本出现退化|
|4|QLoRA训练结束、重新加载适配器、合并再量化|差异第一次出现在保存、重载还是转换|

每一行先用验证集，选定方案后再评独立测试集。记录第一词元、第二词元、正确类别相对最强竞争词元的分数差、实际能否按格式停止。发生翻转时看差值有多小。只知道总共通过了几条，无法判断是不是两条工单刚好互换了对错。

### 再扩到2、4、8卡

**普通DDP。** 每进程一张卡，每张卡各自保存一份量化基础模型和一份适配器。加载时每个进程绑定自己获分配的本地设备，不能把上面单卡示例的0复制到所有进程。按[Transformers的量化训练说明](https://huggingface.co/docs/transformers/v4.51.3/en/quantization/bitsandbytes)，不使用推理时的自动设备映射代替训练的进程分配。

按[原八卡工单实验](../03-经典框架与实战/八卡模型微调.md)维持每步64条、每条两个有效目标、每卡微批2条。1、2、4、8卡分别累积32、16、8、4次。普通DDP只在最后一次反向同步梯度时，若540672个可训练参数的梯度为FP32，合计2.0625MiB。按[环形AllReduce](K09.md)推算，8卡每进程每次更新仅这些梯度的单向发送量约为`2.0625 × 2 × 7 ÷ 8 = 3.609375MiB`。实际通信还可能有初始化、缓冲区和统计操作。

LoRA与QLoRA若同步相同的适配器梯度，冻结的基础权重改成4位，不能再把这笔梯度流量除以4。也不能把约703.88MiB的单份状态除以8。增加数据并行进程，分出去的是样本。

**尝试分片。** 如果一个副本确实放不下，先查最先超预算的阶段。若是长序列的激活，先评估缩小微批并增加累积、激活重算。若是基础模型本身，需要另看[参数分片](K13-FSDP怎样收放参数.md)。按[bitsandbytes的FSDP与QLoRA说明](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/d72cb9cb6046ae17a2cec9bd628b860aa4891110/docs/source/fsdp_qlora.md#L10-L41)，兼容的包装方案可以把打包后的字节放在浮点类型的存储容器里，以便分片。这里的`bnb_4bit_quant_storage`管存放打包数据的容器，`bnb_4bit_compute_dtype`管计算，NF4管编号如何解释。把容器换成BF16并不等于每个原始权重恢复成16位。

先核对实际包装范围、各组存储类型、量化元数据如何随权重恢复，以及冻结参数与可训练参数如何分组。尤其要回看训练准备函数有没有改变非量化部分的类型。单卡能跑不代表直接套上FSDP2就能正确分片。先在两张已分配的卡上核对一次完整的前向、反向、更新和重新加载，再考虑扩展。

### 最后做出选择

把两台机器的记录分开。板型、可用显存、互连、软件和设备分配均未现场核实。各档记录首步与稳定步的显存峰值、最慢进程耗时和严格命中。每步128个有效目标除以该步秒数，得到每秒训练的有效目标数。它和生成服务的输出速度含义不同。

**练习一。** 假设A机在加载BF16基础权重时已经超出可用预算，H机上两种方案都装得下。是否应该让两台都改用QLoRA？A机先估算能被量化的矩阵和未量化部分，若足够就验证单卡QLoRA。若仍不够，再评估分片。H机分别对照质量、吞吐和显存。若LoRA更快且质量相当，H机可以保留LoRA。没有实机读数时，不根据型号指定赢家。

**练习二。** 假设H机单步0.4秒，八卡合计每秒能训练多少有效目标？全局每步已包含128个有效目标，答案为320个，不能再乘8。若每个微批都同步一次，梯度单向发送量约从3.61MiB增加到14.44MiB。更新值接近不代表通信次数相同。

**练习三。** 停用适配器后仍然分错了发票工单，是否能证明回退失败？先确认回退目标。量化模型上停用适配器，回到的是量化基础模型。要回到原始BF16基线，必须使用对应的原始快照与加载方式。保留原始快照修订、量化配置、分词模板、适配器和转换前后的逐条验证记录。若重新量化的产物出现退化，首先恢复那份已验收的产物，再按第一节的四次选择定位差异。
