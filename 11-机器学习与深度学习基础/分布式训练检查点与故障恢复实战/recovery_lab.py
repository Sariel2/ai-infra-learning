"""在内存中把一块稠密参数及Adam的一阶矩、二阶矩从四片改成两片。只用标准库。"""
import argparse
from typing import NamedTuple
from zlib import crc32


STEP = 1200
SIZE = 24
FIELDS = ('w', 'm', 'v')
# 固定同一层、流水段p=0和张量切片t=1。按稠密数据并行编号2d+e递增。
OLD = [8 * 0 + 4 * d + 2 * e + 1 for d in range(2) for e in range(2)]
NEW = [4 * 0 + 2 * e + 1 for e in range(2)]


class Piece(NamedTuple):
    field: str
    rank: int
    step: int
    start: int
    data: tuple


def checksum(piece):
    # 仅作误码演示，校验和留在另存的清单。值均为小于256的整数。
    return crc32(bytes(piece.data))


def checkpoint():
    shards = []
    for k, field in enumerate(FIELDS):
        # 数值只是位置标记。实际的浮点参数与更新见recovery_step.py。
        for i, rank in enumerate(OLD):
            offset = 6 * i
            data = tuple(100 * k + offset + j for j in range(6))
            shards.append(Piece(field, rank, STEP, offset, data))
    manifest = {(s.field, s.rank): checksum(s) for s in shards}
    return shards, manifest


def validate(shards, manifest):
    expected = {(f, r) for f in FIELDS for r in OLD}
    if set(manifest) != expected:
        raise ValueError('清单没有覆盖指定的三种状态和四个源进程')
    found = {}
    for s in shards:
        key = s.field, s.rank
        label = f'{s.field} rank={s.rank}'
        if key not in expected:
            raise ValueError(f'未知分片 {label}')
        if key in found:
            raise ValueError(f'重复分片 {label}')
        if s.step != STEP:
            raise ValueError(f'更新步数不符 {label} step={s.step}')
        if s.start != 6 * OLD.index(s.rank) or len(s.data) != 6:
            raise ValueError(f'区间不符 {label}')
        if checksum(s) != manifest[key]:
            raise ValueError(f'校验失败 {label}')
        found[key] = s
    if expected - found.keys():
        field, rank = sorted(expected - found.keys())[0]
        raise ValueError(f'缺少分片 {field} rank={rank}')
    return found


def reshard(shards, manifest):
    # 全部核对成功才组装。小例子只在内存里拼各自需要的区间。
    src = validate(shards, manifest)
    out = []
    for i, rank in enumerate(NEW):
        lo, hi = i * 12, (i + 1) * 12
        for field in FIELDS:
            data = []
            for old_rank in OLD:
                part = src[field, old_rank]
                a = max(lo, part.start)
                b = min(hi, part.start + len(part.data))
                if a < b:
                    data.extend(part.data[a - part.start:b - part.start])
            if len(data) != hi - lo:
                raise AssertionError('目标区间覆盖不完整')
            out.append(Piece(field, rank, STEP, lo, tuple(data)))
    return out


def batches(dp):
    if dp not in (4, 2):
        raise ValueError('本题只比较稠密DP为4与2的情况')
    cursor = STEP * 16
    return [[cursor + m * dp + lane for lane in range(dp)] for m in range(16 // dp)]


def inject(shards, fault):
    # 保持清单不变，只改变读到的分片。目标为旧进程5的一阶矩。
    parts = list(shards)
    i = next(i for i, s in enumerate(parts) if (s.field, s.rank) == ('m', 5))
    part = parts[i]
    if fault == 'missing':
        parts.pop(i)
    elif fault == 'corrupt':
        parts[i] = part._replace(data=(0,) + part.data[1:])
    elif fault == 'wrong-step':
        parts[i] = part._replace(step=STEP - 1)
    elif fault == 'duplicate':
        parts.append(part)
    else:
        raise ValueError('未知故障')
    return parts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fault', choices=['missing', 'corrupt', 'wrong-step', 'duplicate'],
                        help='让旧进程5的一阶矩缺失、受损、混入旧版本或重复')
    args = parser.parse_args(argv)
    shards, manifest = checkpoint()
    if args.fault:
        shards = inject(shards, args.fault)
    try:
        result = reshard(shards, manifest)
    except ValueError as exc:
        parser.error(f'拒绝恢复，{exc}')

    print(f'step={STEP} old_ranks={OLD} new_ranks={NEW}')
    for s in result:
        print(f'{s.field} rank={s.rank} [{s.start},{s.start + len(s.data)}) '
              f'values={s.data[0]}..{s.data[-1]}')
    print('下一次更新从19200重放。已算到19207，预取到19231，均未提交。')
    for dp in (4, 2):
        rows = batches(dp)
        print(f'dp={dp} micro={len(rows)} samples=16 tokens={16 * 512}')
        print('每行一个微批', rows)


if __name__ == '__main__':
    main()
