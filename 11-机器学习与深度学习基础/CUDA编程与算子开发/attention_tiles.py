"""Single head, D=64, causal or dense self-attention. No dropout or backward."""
import argparse
import math


def scan(scores, values, block):
    """Trace one output channel. None denotes a masked score."""
    if block < 1 or len(scores) != len(values):
        raise ValueError("需要等长输入和正块宽")
    peak, mass, weighted = -math.inf, 0.0, 0.0
    for first in range(0, len(scores), block):
        pairs = [(s, v) for s, v in zip(scores[first:first+block], values[first:first+block])
                 if s is not None]
        if pairs:
            new = max(peak, max(s for s, _ in pairs))
            scale = math.exp(peak-new)
            mass = mass*scale + sum(math.exp(s-new) for s, _ in pairs)
            weighted = weighted*scale + sum(math.exp(s-new)*v for s, v in pairs)
            peak = new
        yield peak, mass, weighted, weighted/mass if mass else 0.0


def demo():
    scores = [1000., 1000., 1000.+math.log(2), 1000.+math.log(2)]
    for title, row, expected in (("full", scores, 7), ("causal row 2", scores[:3]+[None], 5.5)):
        states = list(scan(row, [2., 4., 8., 10.], 2))
        for j, (peak, mass, acc, out) in enumerate(states):
            print(f"{title} block={j} m={peak:.6f} l={mass:.6f} u={acc:.6f} out={out:.6f}")
        if not math.isclose(states[-1][-1], expected, abs_tol=1e-10):
            raise AssertionError(title)


def tiled_cpu(q, k, v, block, causal):
    """Independent CPU version of the recurrence. No score matrix across all blocks."""
    import torch
    n, d = q.shape
    pieces = []
    for i in range(0, n, block):
        query = q[i:i+block]
        rows = torch.arange(i, i+len(query))[:, None]
        peak = q.new_full((len(query), 1), -math.inf)
        mass = torch.zeros_like(peak)
        acc = torch.zeros_like(query)
        for j in range(0, n, block):
            key, val = k[j:j+block], v[j:j+block]
            scores = (query @ key.T) / math.sqrt(d)
            if causal:
                cols = torch.arange(j, j+len(key))[None, :]
                scores = scores.masked_fill(cols > rows, -math.inf)
            # Each real query can see key 0 in block 0.
            new = torch.maximum(peak, scores.amax(1, keepdim=True))
            scale = (peak-new).exp()
            weights = (scores-new).exp()
            mass = mass*scale + weights.sum(1, keepdim=True)
            acc = acc*scale + weights @ val
            peak = new
        pieces.append(acc/mass)
    return torch.cat(pieces)


def cuda_forward(q, k, v, causal):
    import torch
    global triton, tl
    import triton
    import triton.language as tl

    @triton.jit
    def attention_fwd(Q, K, V, O, N, CAUSAL: tl.constexpr, B: tl.constexpr):
        row = tl.program_id(0)*B + tl.arange(0, B)
        dim = tl.arange(0, 64)
        ptr = row[:, None]*64 + dim[None, :]
        qtile = tl.load(Q+ptr, mask=row[:, None] < N, other=0.0)
        peak = tl.full((B,), -float("inf"), tl.float32)
        mass = tl.full((B,), 0.0, tl.float32)
        acc = tl.full((B, 64), 0.0, tl.float32)
        for start in range(0, N, B):
            col = start + tl.arange(0, B)
            offset = col[:, None]*64 + dim[None, :]
            ktile = tl.load(K+offset, mask=col[:, None] < N, other=0.0)
            vtile = tl.load(V+offset, mask=col[:, None] < N, other=0.0)
            s = tl.dot(qtile, tl.trans(ktile)) * 0.125
            valid = (row[:, None] < N) & (col[None, :] < N)
            if CAUSAL:
                valid = valid & (col[None, :] <= row[:, None])
            s = tl.where(valid, s, -float("inf"))
            new = tl.maximum(peak, tl.max(s, axis=1))
            # Even the first iteration is safe for padded rows with no visible key.
            base = tl.where(row < N, new, 0.0)
            scale = tl.exp(peak-base)
            w = tl.exp(s-base[:, None])
            mass = scale*mass + tl.sum(w, axis=1)
            acc = acc*scale[:, None] + tl.dot(w.to(tl.float16), vtile)
            peak = base
        denom = tl.where(row < N, mass, 1.0)
        tl.store(O+ptr, acc/denom[:, None], mask=row[:, None] < N)

    if not all(t.shape == q.shape and t.shape[1:] == (64,) and t.is_cuda and
               t.device == q.device and t.is_contiguous() and t.dtype == torch.float16
               and not t.requires_grad for t in (q, k, v)):
        raise ValueError("需要同一张卡、连续且等形的半精度二维张量，头维为64，仅做前向")
    n = q.shape[0]
    if not 1 <= n <= 2048:
        raise ValueError("本练习只验证1至2048行")
    with torch.cuda.device(q.device):
        result = torch.empty_like(q, dtype=torch.float32)
        attention_fwd[(triton.cdiv(n, 32),)](q, k, v, result, n, causal, 32, num_warps=4)
    return result


def check(n, causal, cuda=False):
    import torch
    import torch.nn.functional as F
    generator = torch.Generator().manual_seed(42)
    # Compare against the same rounded inputs, with the reference computed in FP64.
    q, k, v = [torch.randn(n, 64, generator=generator).half().double() for _ in range(3)]
    ref = F.scaled_dot_product_attention(q[None,None], k[None,None], v[None,None],
                                         is_causal=causal, dropout_p=0.0)[0,0]
    cpu = tiled_cpu(q, k, v, 32, causal)
    torch.testing.assert_close(cpu, ref, atol=1e-11, rtol=1e-11)
    print("CPU", n, "causal", causal, "max_abs", (cpu-ref).abs().max().item())
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("没有可用CUDA设备，GPU部分未验证")
        args = [x.half().cuda() for x in (q, k, v)]
        result = cuda_forward(*args, causal).cpu().double()
        print("Triton", n, "causal", causal, "max_abs", (result-ref).abs().max().item())
        torch.testing.assert_close(result, ref, atol=0.003, rtol=0.003)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="对照PyTorch的CPU参考实现")
    p.add_argument("--cuda", action="store_true", help="额外运行Triton前向内核")
    p.add_argument("--n", type=int, default=65)
    options = p.parse_args()
    if not 1 <= options.n <= 2048:
        p.error("对照长度须在1到2048之间")
    demo()
    if options.check or options.cuda:
        for flag in (False, True):
            check(options.n, flag, options.cuda)
