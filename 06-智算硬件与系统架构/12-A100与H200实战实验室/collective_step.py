"""双机十六卡离线练习。只跟踪贡献者和逻辑字节，不调用GPU或网络。"""
from dataclasses import dataclass
from math import isfinite
import argparse

N = 16
HALF = N // 2
BUCKET = 64  # MiB，单个rank的输入
BLOCK = BUCKET // N
FULL = (1 << N) - 1


@dataclass(frozen=True)
class Hop:
    phase: str
    step: int
    src: int
    dst: int
    block: int
    before: int  # 包含哪些rank的贡献，每个rank占一位
    after: int
    mib: int


def value(mask):
    """每个分块取一个位置，rank r在该位置贡献r+1。"""
    return sum(r + 1 for r in range(N) if mask & (1 << r))


def combine(left, right):
    if left & right:
        raise ValueError("重复计算了同一进程的梯度")
    return left | right


def totals(hops):
    """仅累计跨机边的有效载荷，两个方向分别记账。"""
    volumes = [0, 0]
    for h in hops:
        if h.src // HALF != h.dst // HALF:
            volumes[h.src // HALF] += h.mib
    return tuple(volumes)


def ring(alternate=False):
    """按环上位置编号分块。每轮先拍下所有发送值，再一起处理接收。"""
    order = list(range(N))
    if alternate:
        order = [rank for i in range(HALF) for rank in (i, i + HALF)]
    state = [[1 << r] * N for r in range(N)]
    events = []
    for phase in ("归约", "收集"):
        for step in range(1, N):
            packets = []
            for slot, src in enumerate(order):
                dst = order[(slot + 1) % N]
                block = (slot - step + (1 if phase == "归约" else 2)) % N
                packets.append((src, dst, block, state[src][block]))
            for src, dst, block, mask in packets:
                if phase == "归约":
                    received = combine(state[dst][block], mask)
                else:
                    if mask != FULL:
                        raise ValueError("收集了尚未归约完的分块")
                    received = mask
                state[dst][block] = received
                events.append(Hop(phase, step, src, dst, block, mask, received, BLOCK))
    if any(mask != FULL for row in state for mask in row):
        raise ValueError("有进程没收齐分块")
    return state, events


def tree():
    """每台各一棵本地树，8号向0号归约。用一份掩码代表整桶各位置。"""
    parent = {r: (0 if r == HALF else (r // HALF) * HALF + (r % HALF - 1) // 2)
              for r in range(1, N)}
    state = [1 << r for r in range(N)]
    events = []
    # 这里只检查先后依赖，step为遍历序号，不表示并行调度时间。
    for step, src in enumerate(reversed(range(1, N)), 1):
        dst = parent[src]
        state[dst] = combine(state[dst], state[src])
        events.append(Hop("向上", step, src, dst, -1, state[src], state[dst], BUCKET))
    for dst in range(1, N):
        src = parent[dst]
        state[dst] = state[src]
        events.append(Hop("广播", dst, src, dst, -1, state[src], state[dst], BUCKET))
    if state != [FULL] * N:
        raise ValueError("树没有覆盖全部进程")
    return state, events


def hierarchical():
    """八个本地分段，两机同号双向互发，机内收集。省略机内的逐跳细节。"""
    partial = []
    for base in (0, HALF):
        mask = 0
        for r in range(base, base + HALF):
            mask = combine(mask, 1 << r)
        partial.append([mask] * HALF)
    events = []
    result = [[0] * HALF for _ in range(2)]
    for host in (0, 1):
        for block, mask in enumerate(partial[host]):
            other = 1 - host
            complete = combine(partial[other][block], mask)
            result[other][block] = complete
            events.append(Hop("交换", 1, host * HALF + block, other * HALF + block,
                              block, mask, complete, BUCKET // HALF))
    return [result[r // HALF][:] for r in range(N)], events


def queue_bytes(in_gbps=400, out_gbps=200, duration_us=20, initial=0):
    """固定速率、无丢包、无暂停的单个时间段。1Gb/s持续1微秒是125字节。"""
    if not all(isfinite(x) and x >= 0 for x in (in_gbps, out_gbps, duration_us, initial)):
        raise ValueError("速率、时间和初始队列须为有限非负数")
    return max(0, initial + (in_gbps - out_gbps) * duration_us * 125)


def schedule(a=(10, 16, 22), h=(6, 11, 14), service=(6, 6, 6)):
    """每个桶等两机就绪且上一个桶完成。时间单位为毫秒。"""
    if not a or not len(a) == len(h) == len(service):
        raise ValueError("每桶都需要两机就绪时刻和服务时长")
    rows = []
    end = 0
    for at, ht, duration in zip(a, h, service):
        if not all(isfinite(x) and x >= 0 for x in (at, ht, duration)):
            raise ValueError("时间须为有限非负数")
        start = max(at, ht, end)
        end = start + duration
        rows.append((start, end))
    return rows, end - max(max(a), max(h))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, choices=range(N), default=0)
    parser.add_argument("--middle-ms", type=float, default=6)
    parser.add_argument("--burst-us", type=float, default=20)
    args = parser.parse_args()
    try:
        rows, tail = schedule(service=(6, args.middle_ms, 6))
        queued = queue_bytes(duration_us=args.burst_us)
    except ValueError as error:
        parser.error(str(error))
    state, events = ring()
    print("教学推演，未采集设备数据。连续环中第%d块的跨机记录" % args.block)
    for hop in events:
        if hop.block == args.block and hop.src // HALF != hop.dst // HALF:
            print(f"{hop.phase}第{hop.step}轮 rank {hop.src} 发给 {hop.dst}，"
                  f"发出 {value(hop.before)}，接收处理后 {value(hop.after)}")
    print("已检查", sum(mask == FULL for row in state for mask in row),
          "个位置，和", value(state[0][0]), "等权均值", value(state[0][0]) / N)
    for name, hops in (("连续环", events), ("交错环", ring(True)[1]),
                       ("单树", tree()[1]), ("分层交换", hierarchical()[1])):
        ah, ha = totals(hops)
        print(f"{name} A到H {ah} MiB，H到A {ha} MiB")
    print(f"双流合计400Gb/s，出口200Gb/s，突发结束时积压 {queued:g} 字节")
    print("每桶起止时刻", rows, f"最后就绪后还需 {tail:g} 毫秒")


if __name__ == "__main__":
    main()
