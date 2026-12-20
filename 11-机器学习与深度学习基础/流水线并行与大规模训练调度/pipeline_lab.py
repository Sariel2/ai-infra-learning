"""两段训练流水线的离线时刻表。所有时间都是合成假设，单位为毫秒。"""
import argparse
from collections import deque
from decimal import Decimal, InvalidOperation
from typing import NamedTuple


SCHEDULES = ('GPipe', '1F1B', 'Interleaved')
EDGE_MIB = 2 * 512 * 4096 * 2 // (1024 ** 2)  # 两条序列，BF16，未分片。


class Event(NamedTuple):
    op: str
    block: int
    batch: int
    start: Decimal
    end: Decimal


def order(name, stage, count):
    """先排本段次序。交错采用Megatron的每组两微批、每段两块的特例。"""
    chunks = 2 if name == 'Interleaved' else 1
    # 全局块号按前向顺序编号。S0持有偶数块，S1持有奇数块。
    slots = [(chunk, m) for base in range(0, count, 2)
             for chunk in range(chunks) for m in (base, base + 1)]
    forward = [('F', 2 * chunk + stage, m) for chunk, m in slots]
    backward = [('B', 2 * (chunks - 1 - chunk) + stage, m) for chunk, m in slots]
    if name == 'GPipe':
        return forward + backward[::-1]

    # 预热之后每轮做一次前向、一次反向。首轮的前向不计入预热。
    warm = 1 - stage if chunks == 1 else 2 * (1 - stage) + 2
    actions = forward[:warm]
    for i in range(len(forward) - warm):
        actions.extend([forward[warm + i], backward[i]])
    actions.extend(backward[len(forward) - warm:])
    return actions


def simulate(name, microbatches=4, link_ms=0, split=None):
    """每段只有一个计算资源。传输互不排队，发送端算完即可交给链路。"""
    if name not in SCHEDULES:
        raise ValueError('未知调度')
    if type(microbatches) is not int or microbatches < 2 or microbatches % 2:
        raise ValueError('为了按两批分组比较三种调度，微批数须为不小于2的偶数')
    try:
        link = Decimal(str(link_ms))
    except InvalidOperation as exc:
        raise ValueError('传输时间必须为数字') from exc
    if not link.is_finite() or link < 0:
        raise ValueError('传输时间必须是非负有限数')
    if split is None:
        forward = [Decimal(2), Decimal(2)]
    else:
        if type(split) is not int or not (2 <= split <= 22) or split % 2:
            raise ValueError('交错时每段分成两个等厚块，第一段层数请取2到22的偶数')
        forward = [Decimal('0.2') * split, Decimal('0.1') * (24 - split)]

    chunks = 2 if name == 'Interleaved' else 1
    last_block = chunks * 2 - 1
    queues = [deque(order(name, s, microbatches)) for s in range(2)]
    lines = [[], []]
    finish = {}
    live = [0, 0]
    peaks = [0, 0]
    while any(queues):
        progressed = False
        for s, queue in enumerate(queues):
            if not queue:
                continue
            op, block, m = queue[0]
            # 第一块的输入在时刻0就绪，末块可以直接从本块的前向开始反向。
            if op == 'F' and block == 0:
                ready = Decimal(0)
            else:
                if op == 'F':
                    dep = ('F', block - 1, m)
                elif block == last_block:
                    dep = ('F', block, m)
                else:
                    dep = ('B', block + 1, m)
                if dep not in finish:
                    continue
                ready = finish[dep] + (link if dep[1] != block else 0)
            # 取本段空闲、输入就绪两者中较晚的一刻。
            start = max(ready, lines[s][-1].end) if lines[s] else ready
            end = start + forward[s] * (1 if op == 'F' else 2) / chunks
            finish[queue.popleft()] = end
            lines[s].append(Event(op, block, m, start, end))
            live[s] += 1 if op == 'F' else -1
            peaks[s] = max(peaks[s], live[s])
            progressed = True
        if not progressed:
            raise RuntimeError('两段都在等待尚未完成的依赖')
    if any(live):
        raise AssertionError('没有释放全部激活')

    return dict(lines=lines, peaks=peaks, elapsed=max(line[-1].end for line in lines),
                messages=2 * last_block * microbatches,
                payload_mib=2 * last_block * microbatches * EDGE_MIB)


def number(x):
    return format(x.normalize(), 'f')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--microbatches', type=int, default=4, help='偶数，每个微批固定两条序列')
    parser.add_argument('--link-ms', default='0', help='一次跨段单向传输时间，默认0毫秒')
    parser.add_argument('--split', type=int, help='第一段的层数，取偶数。启用异构单层耗时')
    args = parser.parse_args(argv)
    try:
        runs = [(name, simulate(name, args.microbatches, args.link_ms, args.split)) for name in SCHEDULES]
    except ValueError as exc:
        parser.error(str(exc))

    print('合成时刻表。F块号.微批号和B块号.微批号后标出开始与结束毫秒。')
    print('等速，每段前向2毫秒' if args.split is None else
          f'异构，A端{args.split}层、H端{24 - args.split}层，每层前向分别为0.2和0.1毫秒')
    print('反向耗时是前向的两倍。交错把每段拆成等厚两块。传输只延迟接收，不模拟争用。')
    print(f'本轮{args.microbatches * 1024}个词元，单次传输{EDGE_MIB}MiB，时延{args.link_ms}毫秒。')
    for name, result in runs:
        print(f"\n{name} elapsed_ms={number(result['elapsed'])} peak_blocks={result['peaks']} "
              f"messages={result['messages']} payload_MiB={result['payload_mib']}")
        for s, line in enumerate(result['lines']):
            print(f'S{s}', ' '.join(f'{e.op}{e.block}.{e.batch}={number(e.start)}-{number(e.end)}'
                                    for e in line))
    print('peak_blocks按每一块的一份激活计，到对应反向结束才释放。payload_MiB按发送端计两向合计。')
    print('计时到最后一个反向结束，未加优化器、梯度同步和其他工作。')


if __name__ == '__main__':
    main()
