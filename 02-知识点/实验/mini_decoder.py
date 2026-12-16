"""K05 单层、单头、二维、四词元的教学解码器。只用手写权重，不访问网络或GPU。"""
from math import cos, sin, sqrt, exp

E = [[1, 0], [0, 1], [1, 1], [-1, 0]]

def norm(x):
    scale = sqrt(sum(t*t for t in x) / 2 + 1e-6)
    return [t/scale for t in x]

def rotate(a, b, p):
    return [a*cos(p)-b*sin(p), a*sin(p)+b*cos(p)]

def step(token, cache):
    x = E[token]
    a, b = norm(x)
    p = len(cache)
    q = rotate(a, 2*b, p)
    k = rotate(a, b, p)
    v = [2*a + 4*b, b]
    cache.append((k, v))
    scores = [(q[0]*key[0]+q[1]*key[1])/sqrt(2) for key, _ in cache]
    peak = max(scores)
    z = [exp(s-peak) for s in scores]
    w = [t/sum(z) for t in z]
    mix = [sum(wi*val[j] for wi, (_, val) in zip(w, cache)) for j in range(2)]
    y = [x[j]+mix[j] for j in range(2)]
    h = norm(y)
    out = norm([u + t*t/(1+exp(-t)) for u, t in zip(y, h)])
    return [out[0]*r + out[1]*s for r, s in E]

def forward(ids):
    cache = []
    return [step(i, cache) for i in ids]


def torch_model():
    """另一条路径同时计算所有位置，用三角掩码阻止读取未来位置。"""
    import torch
    from torch import nn

    class TinyDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding.from_pretrained(torch.tensor(E, dtype=torch.float64))
            self.q_proj = nn.Linear(2, 2, bias=False).double()
            self.v_proj = nn.Linear(2, 2, bias=False).double()
            with torch.no_grad():
                # Linear按输入乘权重转置计算，下面每一行产生一个输出分量。
                self.q_proj.weight.copy_(torch.tensor([[1, 0], [0, 2]]))
                self.v_proj.weight.copy_(torch.tensor([[2, 4], [0, 1]]))

        @staticmethod
        def rms(x):
            return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)

        def forward(self, ids):
            x = self.embedding(ids)
            h = self.rms(x)
            p = torch.arange(len(ids), dtype=x.dtype, device=x.device)

            def rope(t):
                a, b = t.unbind(dim=-1)
                return torch.stack([a*p.cos()-b*p.sin(), a*p.sin()+b*p.cos()], dim=-1)

            q, k, v = rope(self.q_proj(h)), rope(h), self.v_proj(h)
            scores = q @ k.T / sqrt(2)
            future = torch.ones_like(scores, dtype=torch.bool).triu(1)
            weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
            y = x + weights @ v
            h = self.rms(y)
            out = self.rms(y + nn.functional.silu(h) * h)
            return out @ self.embedding.weight.T

    return TinyDecoder().eval()


def run(check_torch):
    ids = [0, 1, 2]
    reference = forward(ids)
    print("每行4个词元的分数")
    for row in reference:
        print([round(t, 4) for t in row])
    # 只改最后一个位置。若模型忽略全部输入，第二条检查会发现。
    alternate = forward([0, 1, 3])
    assert reference[:2] == alternate[:2]
    assert reference[2] != alternate[2]
    assert reference[1] != forward([3, 1, 2])[1]  # 可见前文会影响输出
    cache = []
    for i in ids:
        row = step(i, cache)
    generated = max(range(len(E)), key=row.__getitem__)
    print("新增ID", generated, "送回前的缓存长度", len(cache))
    assert len(cache) == len(ids)
    cached_logits = step(generated, cache)
    assert cached_logits == forward(ids + [generated])[-1]
    print("送回后的缓存长度", len(cache), "因果性与增量结果核对通过")

    if check_torch:
        import torch
        model = torch_model()
        # 逐行比较所有分数，不能只看最大项的下标。
        worst = 0.0
        with torch.no_grad():
            for seq in (ids, [0, 1, 3], [3, 1, 2], ids + [generated], [1], [2, 2, 0, 1, 3]):
                got = model(torch.tensor(seq, dtype=torch.long, device="cpu"))
                expected = torch.tensor(forward(seq), dtype=torch.float64)
                error = (got - expected).abs().max().item()
                assert error < 1e-10, (seq, error)
                worst = max(error, worst)
        print(f"PyTorch {torch.__version__} CPU一次算完整段，6组最大绝对误差 {worst:.3g}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", action="store_true", help="另用已安装的PyTorch做全序列对照")
    run(parser.parse_args().torch)
