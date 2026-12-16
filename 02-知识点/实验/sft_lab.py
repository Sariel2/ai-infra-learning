"""K14. 默认只用标准库。--cpu 用已有PyTorch，不加载外部模型。"""
import argparse
import math

import finetune as lesson

# bitsandbytes 0.45.5 的 NF4 代表值。这里只在CPU上计算最近值，不实现4位打包。
NF4 = (-1., -.6961928009986877, -.5250730514526367, -.39491748809814453,
       -.28444138169288635, -.18477343022823334, -.09105003625154495, 0.,
       .07958029955625534, .16093020141124725, .24611230194568634, .33791524171829224,
       .44070982933044434, .5626170039176941, .7229568362236023, 1.)
E = ((1., 0.), (0., 1.), (-1., 0.))
W = ((1., 0.), (0., 1.))


def dot(a, b):
    return sum(x*y for x,y in zip(a,b))


def matvec(m, x):
    return [dot(row,x) for row in m]


def outer(x, y):
    return [[u*v for v in y] for u in x]


def move(m, grad, lr):
    return [[a-lr*b for a,b in zip(row,delta)] for row,delta in zip(m,grad)]


def tied(e=E, w=W, source=0, target=1):
    """三词元语言模型。输入嵌入和输出词表使用同一个矩阵。"""
    x = e[source]
    h = matvec(w,x)
    z = matvec(e,h)
    scores = [math.exp(j-max(z)) for j in z]
    p = [j/sum(scores) for j in scores]
    dz = [v-int(j==target) for j,v in enumerate(p)]
    dh = matvec(zip(*e),dz)
    dx = matvec(zip(*w),dh)
    de = outer(dz,h)
    de[source] = [g+d for g,d in zip(de[source],dx)]
    return -math.log(p[target]), p, de, outer(dh,x)


def state_bytes(n=494032768, lora=540672, quantized=357826560):
    if not (0 < quantized <= n and lora > 0):
        raise ValueError("请检查总量、量化范围与适配器参数")
    # 按64一组，256个一级尺度再成一组，未计固定元数据与小块对齐差额。
    groups = (quantized+63)//64
    scales = groups+4*((groups+255)//256)
    return (16*n, 2*n+16*lora, (quantized+1)//2+scales+4*(n-quantized)+16*lora)


def nf4(values):
    if len(values) != 64 or not all(map(math.isfinite,values)):
        raise ValueError("本例只处理含64个有限值的一组")
    scale = max(map(abs,values))
    return [scale*min(NF4,key=lambda r:abs(x-scale*r)) for x in values]


def tiny_batch():
    codes, targets = [], []
    for _, text, label in lesson.dataset()["train"]:
        feature = lesson.features(text)
        if sum(feature) != 1:
            raise ValueError("本例每条仅包含一个意图")
        # 只读输入中的关键词，不用标准答案构造提示。
        prompt = [7, 1 if feature[0] else 2, 3]
        ids, _, labels = lesson.collate(prompt,[4 if label=="A" else 5,6],0,5)
        codes.append(ids)
        targets.append(labels)
    return codes, targets


def tiny_net(torch, mode):
    if mode not in ("full", "lora", "nf4-demo"):
        raise ValueError("未知方法")
    torch.manual_seed(14)
    nn = torch.nn
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.e = nn.Parameter(torch.randn(8,8,dtype=torch.float64)*.3)
            for name in ("q","k","v"):
                w = torch.randn(8,8,dtype=torch.float64)*.2
                if mode == "nf4-demo":
                    w = torch.tensor(nf4(w.flatten().tolist()),dtype=w.dtype).view_as(w)
                setattr(self,name,nn.Parameter(w))
            if mode != "full":
                self.requires_grad_(False)
                for name in ("q","v"):
                    setattr(self,name+"a",nn.Parameter(torch.randn(2,8,dtype=w.dtype)*.3))
                    setattr(self,name+"b",nn.Parameter(torch.zeros(8,2,dtype=w.dtype)))

        def forward(self, ids):
            x = self.e[ids]
            def linear(name):
                w = getattr(self,name)
                if mode != "full" and name in ("q","v"):
                    w = w + getattr(self,name+"b") @ getattr(self,name+"a")
                return x @ w.T
            scores = linear("q") @ linear("k").transpose(-2,-1)/math.sqrt(8)
            upper = torch.ones_like(scores,dtype=torch.bool).triu(1)
            attn = scores.masked_fill(upper, -math.inf).softmax(-1)
            return (x + attn @ linear("v")) @ self.e.T
    return Tiny()


def train_cpu(torch, mode, steps=16, partitions=8):
    """单个CPU进程模拟不同批次切分。对照逐格梯度，避免只核对loss。"""
    if partitions not in (1,2,4,8) or not 1 <= steps <= 32:
        raise ValueError("仅支持1/2/4/8份和1到32步")
    torch.set_num_threads(1)
    net = tiny_net(torch,mode)
    xs, ys = map(torch.tensor,tiny_batch())
    params = [p for p in net.parameters() if p.requires_grad]
    frozen = [(p,p.detach().clone()) for p in net.parameters() if not p.requires_grad]
    opt = torch.optim.AdamW(params,lr=.05,weight_decay=0.)
    batches = [lesson.microbatches(partitions,r) for r in range(partitions)]
    rows = []
    def nll(x,y):
        logits = net(x)[:,:-1]
        return torch.nn.functional.cross_entropy(logits.reshape(-1,8),y[:,1:].reshape(-1),
                                                  reduction="sum",ignore_index=-100)
    count = int(ys[:,1:].ne(-100).sum())
    if count != 128:
        raise ValueError("应有64个类别与64个结束标记")
    for step in range(steps+1):
        opt.zero_grad(set_to_none=True)
        loss = nll(xs,ys)/count
        ids = xs[:,:3]
        with torch.no_grad():
            first_logits = net(ids)[:,-1]
            first_prob = first_logits.softmax(-1).gather(1,ys[:,3:4]).mean().item()
            ids = torch.cat((ids,first_logits.argmax(-1,keepdim=True)),dim=1)
            ids = torch.cat((ids,net(ids)[:,-1].argmax(-1,keepdim=True)),dim=1)
        row = dict(step=step, loss=loss.item(), first=int((ids[:,3]==ys[:,3]).sum()),
                   exact=int(ids[:,3:].eq(ys[:,3:]).all(dim=1).sum()),
                   gold=first_prob, out_a=int(ids[0,3]), out_b=int(ids[1,3]))
        rows.append(row)
        if step == steps:
            break
        ref = torch.autograd.grad(loss,params)
        # 线性相加等价于各进程先乘D/T、最后DDP除以D。这里没有真实通信。
        for groups in batches:
            for idx in groups:
                (nll(xs[idx],ys[idx])/count).backward()
        err = max(float((p.grad-g).abs().max()) for p,g in zip(params,ref))
        if not math.isfinite(err) or err > 1e-10:
            raise ValueError("分批梯度不一致")
        row["grad_err"] = err
        if mode != "full":
            row["norm_a"] = float(net.qa.grad.norm())
            row["norm_b"] = float(net.qb.grad.norm())
        opt.step()
        if any(p.grad is not None or not torch.equal(p,start) for p,start in frozen):
            raise ValueError("冻结参数发生变化")
    return sum(p.numel() for p in params),rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu",action="store_true")
    args=ap.parse_args()
    loss,p,de,dw=tied()
    print("初始概率", [round(v,6) for v in p], "损失",round(loss,6))
    print("共享嵌入梯度",de,"中间矩阵梯度",dw)
    print("同时更新后",tied(move(E,de,.1),move(W,dw,.1))[:2])
    print("固定0.5B示例，全量、LoRA、QLoRA部分状态MiB",*[round(v/2**20,2) for v in state_bytes()])
    if args.cpu:
        import torch
        print("单CPU进程教学对照",torch.__version__,"NF4仅重建浮点矩阵，未运行4位内核")
        for mode in ("full","lora","nf4-demo"):
            count,rows=train_cpu(torch,mode)
            print(mode,count,"最大梯度误差",max(r.get("grad_err",0.) for r in rows))
            for i in (0,1,8,12,16):
                print(i, {key:round(value,7) for key,value in rows[i].items() if key != "grad_err"})


if __name__ == "__main__":
    main()
