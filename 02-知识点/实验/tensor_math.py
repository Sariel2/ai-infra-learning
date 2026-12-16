"""K03纸笔题的CPU复算。只用标准库，不模拟GPU指令次序或计时。"""

import math
import struct


U = 1 / 256
A = ((1 + U, U, U, U), (1, -1, 1, -1))
B = ((1, 2), (1, 3), (1, 4), (1, 5))


def fp32(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def bf16(x):
    """先取FP32值，再把尾部16位按最近偶数舍入。仅用于本课的有限数。"""
    value = fp32(x)
    if not math.isfinite(value):
        raise ValueError("例题只处理有限数")
    bits = struct.unpack(">I", struct.pack(">f", value))[0]
    high, low = divmod(bits, 1 << 16)
    if low > 0x8000 or (low == 0x8000 and high % 2 == 1):
        high += 1
    return struct.unpack(">f", struct.pack(">I", high << 16))[0]


def partials(row, column, rounding):
    """按下标从左到右相加，调用方决定每次相加后保留多少位。"""
    if len(row) != len(column) or not row:
        raise ValueError("点积两边长度要相同且非空")
    acc = 0
    steps = []
    for x, y in zip(row, column):
        acc = rounding(acc + x * y)
        steps.append(acc)
    return steps


def multiply(a, b, rounding):
    if not a or not b or not b[0] or any(len(r) != len(b[0]) for r in b):
        raise ValueError("矩阵不能为空，B的各行要等长")
    return [[partials(row, col, rounding)[-1] for col in zip(*b)] for row in a]


def to_bf16(matrix):
    return [[bf16(value) for value in row] for row in matrix]


def output_positions(lane):
    """PTX 8.5 浮点mma.m16n8k16的四个累加项。不能据此索引WMMA片段。"""
    if type(lane) is not int or not 0 <= lane < 32:
        raise ValueError("线程束内编号应为0到31")
    group, offset = divmod(lane, 4)
    return [(r, c) for r in (group, group + 8) for c in (2 * offset, 2 * offset + 1)]


def work(m, k=4096, n=4096):
    """输入各读一次、输出写一次，三者均为BF16。累加器不写回中间结果。"""
    if any(type(v) is not int or v < 1 for v in (m, k, n)):
        raise ValueError("矩阵维度应为正整数")
    return 2 * m * n * k, 2 * (m * k + k * n + m * n)


def main():
    a, b = to_bf16(A), to_bf16(B)
    col = [row[0] for row in b]
    result = multiply(a, b, fp32)
    print("原输入，FP32累加", multiply(A, B, fp32))
    print("BF16输入的第一行", a[0])
    print("左上角逐项保留BF16", partials(a[0], col, bf16))
    print("左上角逐项保留FP32", partials(a[0], col, fp32))
    print("BF16输入，FP32累加", result)
    print("最后写回BF16", to_bf16(result))
    for lane in (0, 5, 31):
        print(f"lane {lane}", output_positions(lane))
    owner = next(i for i in range(32) if (4, 34 - 32) in output_positions(i))
    score = partials([17, 18, 19, 20], [35, 36, 37, 38], fp32)[-1]
    print(f"C[4,34] 由lane {owner}持有，FP32累加为{score:g}，写回BF16得到{bf16(score):g}")
    print("M   浮点运算次数   最低读写MiB   每字节浮点运算次数")
    for m in (1, 128, 512):
        ops, size = work(m)
        print(f"{m:3d} {ops:12d} {size / 2**20:13.6f} {ops / size:10.4f}")


if __name__ == "__main__":
    main()
