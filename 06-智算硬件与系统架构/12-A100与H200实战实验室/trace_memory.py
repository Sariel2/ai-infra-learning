"""CPU-only reference for trace_tile.cu. No device access, timing or cache simulation."""
import argparse
import struct

M, K, N, PITCH = 5, 4, 35, 48


def fp32(x):
    return struct.unpack("!f", struct.pack("!f", x))[0]


def rounding():
    # This one product is exact in binary64, so a single final FP32 rounding
    # models its fused result. This is not a general FP32 FMA implementation.
    a, b = 1.0 + 2.0**-13, 1.0 - 2.0**-13
    return fp32(fp32(a * b) - 1.0), fp32(a * b - 1.0)


def sectors(elements):
    """Distinct 32-byte sectors per warp instruction, aligned 4-byte elements."""
    return tuple(sorted({i // 8 for i in elements}))


def banks(pitch):
    """One warp reads one column, one 32-bit word per lane."""
    unique = [set() for _ in range(32)]
    for lane in range(32):
        word = lane * pitch
        unique[word % 32].add(word)
    return sum(bool(b) for b in unique), max(map(len, unique))


def trace(step=1):
    if type(step) is not int or step not in (1, 8):
        raise ValueError("step must be 1 or 8")
    a = list(range(1, M * K + 1))
    b = [-1] * (K * N * step)
    c = [-1] * (M * PITCH)
    for k in range(K):
        for col in range(N):
            b[(k * N + col) * step] = k + col + 1
    counts = dict(warps=0, active=0, fma=0, a_sectors=0, b_sectors=0, c_sectors=0)
    tail = []
    for by in range(2):
        for bx in range(3):
            for warp in range(2):
                positions = [(4*by + 2*warp + lane//16, 16*bx + lane%16)
                             for lane in range(32)]
                live = [(row, col) for row, col in positions if row < M and col < N]
                if not live:
                    continue
                counts["warps"] += 1
                counts["active"] += len(live)
                partial = [0]*len(live)
                for k in range(K):
                    ai = [row*K+k for row, col in live]
                    bi = [(k*N+col)*step for row, col in live]
                    counts["a_sectors"] += len(sectors(ai))
                    counts["b_sectors"] += len(sectors(bi))
                    counts["fma"] += len(live)
                    for i, (ia, ib) in enumerate(zip(ai, bi)):
                        partial[i] += a[ia]*b[ib]
                        if live[i] == (4, 34):
                            tail.append((k, ia, ib, tuple(sectors(bi)), partial[i]))
                ci = [row*PITCH+col for row, col in live]
                counts["c_sectors"] += len(sectors(ci))
                for idx, value in zip(ci, partial):
                    assert c[idx] == -1
                    c[idx] = value
    return counts, tail, c


def main():
    cli = argparse.ArgumentParser(description="只算线程、地址和结果，不模拟时钟或缓存命中。")
    cli.add_argument("--step", type=int, choices=[1, 8], default=1)
    step = cli.parse_args().step
    counts, tail, result = trace(step)
    print("第4行第34列 | k | A下标 | B下标 | 所在warp本次B加载覆盖的扇区 | 累加")
    for row in tail:
        print(*row, sep="  ")
    assert result[4*PITCH+34] == 2706 and result.count(-1) == 65
    print("有有效输出的warp数、有效线程数和标量乘加次数及扇区数", counts)
    print("step", step, "有效值", len(result)-result.count(-1), "未改动的保护位", result.count(-1))
    print("每行32字和33字的列读取，分别列出用到的bank数和最忙bank的不同字数", banks(32), banks(33))
    print("分步舍入和融合舍入", *rounding())


if __name__ == "__main__":
    main()
