"""K05. Run the CPU demonstration by default. CUDA is opt-in via --gpu."""
import argparse
from math import exp, inf, isfinite, log, sqrt
from statistics import median


def row(query, keys, values, visible, block):
    """One query, left-to-right causal prefix. Scores are kept for one block."""
    largest, total = -inf, 0.0
    acc = [0.0] * len(values[0])
    for start in range(0, visible, block):
        end = min(start + block, visible)
        scores = [sum(x*y for x, y in zip(query, keys[i])) / sqrt(len(query))
                  for i in range(start, end)]
        peak = max(largest, max(scores))
        alpha = exp(largest - peak)
        p = [exp(s - peak) for s in scores]
        total = total * alpha + sum(p)
        for j in range(len(acc)):
            acc[j] = acc[j] * alpha + sum(w * values[start+i][j]
                                         for i, w in enumerate(p))
        largest = peak
    return [x / total for x in acc]


def causal(q, k, v, block):
    """Single head, same starting position and sequence length for Q, K and V."""
    if not q or len(q) != len(k) or len(q) != len(v) or block < 1:
        raise ValueError("需要等长非空的Q、K、V，块宽须为正")
    for matrix, width in ((q, len(q[0])), (k, len(q[0])), (v, len(v[0]))):
        if not width or any(len(a) != width or not all(map(isfinite, a)) for a in matrix):
            raise ValueError("请检查向量宽度和输入数值")
    return [row(query, k, v, i + 1, block) for i, query in enumerate(q)]


def demo():
    q = [[1.]] * 4
    k = [[1000.], [1000.], [1000. + log(2)], [1000. + log(2)]]
    v = [[2.], [4.], [8.], [10.]]
    for block in (1, 2, 3, 4):
        result = causal(q, k, v, block)
        print("块宽", block, "输出", [round(x[0], 6) for x in result])
    changed = causal(q, k, v[:3] + [[100.]], 2)
    print("末项改为100", [round(x[0], 6) for x in changed])


def gpu_demo():
    """Optional PyTorch 2.8 test. No fallback to a different SDPA backend."""
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if not torch.cuda.is_available():
        raise SystemExit("当前环境没有可用的CUDA设备")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    torch.manual_seed(5)
    for n in (512, 2048):
        shape = (1, 4, n, 64)
        q, k, v = [torch.randn(shape, device="cuda", dtype=torch.float16) for _ in range(3)]

        def run():
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)

        backends = (SDPBackend.MATH, SDPBackend.FLASH_ATTENTION)
        with sdpa_kernel(backends[0]):
            ref = run()
        with sdpa_kernel(backends[1]):
            got = run()
        print(shape, "最大绝对误差", (ref.float() - got.float()).abs().max().item())
        torch.testing.assert_close(got, ref, atol=0.005, rtol=0.005)
        del ref, got
        for backend in backends:
            with sdpa_kernel(backend):
                for _ in range(5):
                    run()
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                times = []
                for _ in range(7):
                    start.record()
                    for _ in range(20):
                        run()
                    end.record()
                    end.synchronize()
                    times.append(start.elapsed_time(end) / 20)
                peak = (torch.cuda.max_memory_allocated() - base) / 2**20
                print(backend, "每次前向中位数(ms)", round(median(times), 5),
                      "张量峰值增量(MiB)", round(peak, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="仅在独立CUDA测试机运行")
    if parser.parse_args().gpu:
        gpu_demo()
    else:
        demo()
