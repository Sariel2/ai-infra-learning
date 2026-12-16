"""K03单个warp和单轮矩阵分块的地址推演。无GPU操作，不预测缓存命中和耗时。"""
import argparse
from collections import defaultdict
from typing import NamedTuple


WARP = 32
TILE = 16
K = N = 4096
ROWS = (1, 128, 512)


class Reads(NamedTuple):
    elements: int  # 活跃线程各读一个标量，重复也计入
    sectors: int   # 同一次warp指令内的32字节扇区去重


def global_read(indices, width=4):
    """索引以元素计。数组基址按32字节对齐，2或4字节元素都不会横跨扇区。"""
    if width not in (2, 4) or len(indices) > WARP or any(i < 0 for i in indices):
        raise ValueError("检查单个warp的活跃线程数、元素下标和字节数。")
    return Reads(len(indices), len({i * width // 32 for i in indices}))


def shared_read(words):
    """一次warp标量FP32读。相同字只读一次，每个bank数不同字的数量。"""
    if len(words) > WARP or any(i < 0 for i in words):
        raise ValueError("只处理一个warp的非负字下标。")
    banks = defaultdict(set)
    for word in words:
        banks[word % 32].add(word)
    return len(banks), max(map(len, banks.values()), default=0)


def tile_reads(m, width=4):
    """只推演左上角输出块的第一轮，跳过越界全局读，忽略输出写回。"""
    if m < 1:
        raise ValueError("至少需要一行。")
    plain, tiled = [], []
    for first in range(0, TILE * TILE, WARP):
        xy = [(lane % TILE, lane // TILE) for lane in range(first, first + WARP)]
        active = [(x, y) for x, y in xy if y < m]
        for p in range(TILE):
            # 两条不同的加载指令，A和B的基址分开计算。
            plain.append(global_read([y * K + p for x, y in active], width))
            plain.append(global_read([p * N + x for x, y in active], width))
        # M=1时其他行的线程仍要合作加载B，A越界的位置在共享内存里补零。
        tiled.append(global_read([y * K + x for x, y in active], width))
        tiled.append(global_read([y * N + x for x, y in xy], width))

    def total(ops):
        return Reads(sum(op.elements for op in ops), sum(op.sectors for op in ops))

    return total(plain), total(tiled)


def staged_product(order):
    """只看A[0,15]乘共享内存中的B块末行。旧槽值7是示例给定的。"""
    slot = 7
    for action in order:
        if action == "本轮写入":
            slot = 3
        elif action == "下一轮覆盖":
            slot = 5
        elif action == "读取":
            return 2 * slot
        else:
            raise ValueError("不认识的操作。")
    raise ValueError("缺少读取操作。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32",
                        help="只改全局读取的元素大小，共享内存部分固定为FP32")
    parser.add_argument("--offset", type=int, default=0, help="自选读取起点，以元素计")
    parser.add_argument("--stride", type=int, default=1, help="自选相邻线程的元素间距")
    parser.add_argument("--pitch", type=int, default=32, help="共享内存相邻两行起点相隔几个FP32")
    parser.add_argument("--trace", action="store_true", help="打印自选模式下每个线程的地址")
    args = parser.parse_args(argv)
    if args.offset < 0 or args.stride < 0 or args.pitch < 32:
        parser.error("offset和stride不能为负，pitch至少为32。")
    width = 4 if args.dtype == "fp32" else 2
    lanes = range(WARP)
    print("地址推演，不运行GPU。全局读取", args.dtype.upper(), "每个元素", width, "字节")
    print("访问方式 线程读数 不同字节 扇区数 扇区覆盖字节")
    for name, offset, stride in (("连续", 0, 1), ("偏移1", 1, 1), ("跨行", 0, N),
                                 ("自选", args.offset, args.stride)):
        indices = [offset + lane * stride for lane in lanes]
        reads = global_read(indices, width)
        print(name, reads.elements, len(set(indices)) * width, reads.sectors, reads.sectors * 32)

    print("共享内存FP32 访问bank数 最多同bank不同字数")
    for name, step in (("行读", 1), ("列读32", 32), ("列读33", 33),
                       ("广播", 0), ("自选列读", args.pitch)):
        print(name, *shared_read([lane * step for lane in lanes]))
    print("块内A", *shared_read([lane // TILE * TILE for lane in lanes]))
    print("块内B", *shared_read([lane % TILE for lane in lanes]))
    if args.trace:
        print("线程 全局元素下标 字节偏移 扇区号 共享FP32字下标 bank号")
        for lane in lanes:
            index = args.offset + lane * args.stride
            word = lane * args.pitch
            print(lane, index, index * width, index * width // 32, word, word % 32)

    print("左上角16×16块，第一轮。M 朴素读数 分块读数 朴素扇区 分块扇区")
    for m in ROWS:
        plain, tiled = tile_reads(m, width)
        print(m, plain.elements, tiled.elements, plain.sectors, tiled.sectors)
    print("同一项的乘积，三种假设顺序")
    for order in (("本轮写入", "读取", "下一轮覆盖"),
                  ("读取", "本轮写入", "下一轮覆盖"),
                  ("本轮写入", "下一轮覆盖", "读取")):
        print(" → ".join(order), staged_product(order))


if __name__ == "__main__":
    main()
