"""K03线程编号、越界和单SM驻留上界。只做整数推演，不访问GPU。"""

import argparse
from collections import Counter
from typing import NamedTuple


WARP = 32
M, K, N = 5, 4, 35
SM_KIB = {"SM80": 164, "SM90": 228}


def ceil_div(a, b):
    return (a + b - 1) // b


def block_size(threads):
    if not 1 <= threads <= 1024:
        raise ValueError("每块需要1～1024个线程。")


def vector(n, threads):
    block_size(threads)
    if n < 1:
        raise ValueError("本练习至少要有一个向量元素。")
    blocks = ceil_div(n, threads)
    _, local = divmod(n - 1, threads)
    warp, lane = divmod(local, WARP)
    return blocks, blocks * threads - n, warp, lane


class Owner(NamedTuple):
    bx: int
    by: int
    tx: int
    ty: int
    warp: int
    lane: int


def owners(width, height, bug=False):
    """枚举所有实际发出的线程，越界者仍计入该warp，但不写C。"""
    if min(width, height) < 1:
        raise ValueError("块的两个维度都要为正。")
    block_size(width * height)
    for by in range(ceil_div(M, height)):
        for bx in range(ceil_div(N, width)):
            for ty in range(height):
                for tx in range(width):
                    warp, lane = divmod(ty * width + tx, WARP)
                    row = by * height + ty
                    col = bx * (height if bug else width) + tx
                    yield Owner(bx, by, tx, ty, warp, lane), row, col


def matrix(width, height, bug=False):
    """记录每个位置的所有写入者，避免相同数值覆盖时漏掉冲突。"""
    writers = {(r, c): [] for r in range(M) for c in range(N)}
    counts = Counter()
    for who, r, c in owners(width, height, bug):
        inside = r < M and c < N
        counts[who.bx, who.by, who.warp] += int(inside)
        if inside:
            writers[r, c].append(who)
    return writers, counts


def products(row, col):
    if not (0 <= row < M and 0 <= col < N):
        raise ValueError("输出下标越界。")
    return [(K * row + k + 1) * (k + col + 1) for k in range(K)]


def limits(arch, threads, registers, shared_kib):
    """忽略寄存器分配粒度等因素，仅给定资源模型的乐观上界。"""
    block_size(threads)
    if arch not in SM_KIB or not 1 <= registers <= 255 or shared_kib < 0:
        raise ValueError("请检查架构、每线程寄存器数（1～255）和每块共享内存（非负KiB）。")
    warps = ceil_div(threads, WARP)
    # 每个warp按32个位置估算寄存器。CUDA另为每块预留1KiB共享内存。
    caps = (32, 2048 // threads, 64 // warps,
            65536 // (warps * WARP * registers), SM_KIB[arch] // (shared_kib + 1))
    return caps, min(caps) * warps


def run(args):
    n, t = args.n, args.threads
    blocks, extra, w, lane = vector(n, t)
    width, height = args.shape
    writers, counts = matrix(width, height, args.bug)
    budgets = {arch: limits(arch, t, args.registers, args.shared_kib) for arch in SM_KIB}
    print("离线手算模型，不查询GPU，不模拟时钟或实测性能。")
    print(f"向量 n={n}，每块{t}线程，{blocks}块，越界{extra}线程。")
    print(f"i={n - 1} 在块{blocks - 1}、线程{(n - 1) % t}、warp{w}、lane{lane}，"
          f"写出{n + 1}。")

    grid = (ceil_div(N, width), ceil_div(M, height))
    print(f"矩阵 M={M} K={K} N={N}，块{(width, height)}，网格{grid}。")
    if args.bug:
        print("故意改错：计算列号时，把块宽换成了块高。")
    for by in range(grid[1]):
        for bx in range(grid[0]):
            active = [counts[bx, by, j] for j in range(ceil_div(width * height, WARP))]
            print(f"块({bx},{by}) 各warp参与写回的线程数 {active}")
    missing = sum(not group for group in writers.values())
    conflicts = sum(len(group) > 1 for group in writers.values())
    print(f"共{len(writers)}个输出，漏写{missing}个位置，多线程争写{conflicts}个位置。")
    if missing or conflicts:
        for r, c in ((0, width if height > width else height), (M - 1, N - 1)):
            if (r, c) in writers:
                print(f"C[{r},{c}]写入者数量 {len(writers[r, c])}")
        print("编号检查未通过，不把争写顺序当作合法结果。")
        return 1
    last = writers[M - 1, N - 1][0]
    terms = products(M - 1, N - 1)
    print(f"C[{M - 1},{N - 1}] 属于块({last.bx},{last.by})、线程({last.tx},{last.ty})、"
          f"warp{last.warp}、lane{last.lane}。")
    print(" + ".join(map(str, terms)), "=", sum(terms))

    print(f"假设另一内核每块{t}线程，每线程{args.registers}个寄存器，"
          f"每块申请{args.shared_kib}KiB共享内存。")
    print("单SM各项块数上限依次按块数、线程、warp、寄存器、共享内存计算。")
    for arch, (caps, resident_warps) in budgets.items():
        if resident_warps:
            print(f"{arch} {caps} → 至多{min(caps)}块，{resident_warps}个warp，"
                  f"占用率上界{resident_warps / 64:.2%}")
        else:
            print(f"{arch} {caps} → 一个完整块都放不下，不能按此配置启动。")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000, help="向量长度")
    parser.add_argument("--threads", type=int, default=256, help="向量和驻留练习的每块线程数")
    parser.add_argument("--shape", type=int, nargs=2, default=(16, 4),
                        metavar=("X", "Y"), help="矩阵练习的块宽和块高")
    parser.add_argument("--bug", action="store_true", help="故意用块高代替列方向的块宽")
    parser.add_argument("--registers", type=int, default=32, help="每线程32位寄存器个数")
    parser.add_argument("--shared-kib", type=int, default=32, help="程序每块申请的共享内存KiB")
    try:
        return run(parser.parse_args(argv))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
