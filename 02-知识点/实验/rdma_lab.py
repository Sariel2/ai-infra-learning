"""K17离线练习。只移动整数、计算字节和时间，不连接网卡、GPU或远程主机。"""
import argparse
from dataclasses import dataclass, field
from math import isfinite


MIB = 1024 * 1024
RANKS = (2, 4, 8, 16)


def positive(value):
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise ValueError("参数必须是有限的正数")
    return number


@dataclass
class Receiver:
    """简化一条RC连接。把通知和消费确认分开，不模拟硬件超时或重试。"""
    credits: int = 1
    slots: dict = field(default_factory=dict)

    def write(self, slot, generation, notify):
        if slot in self.slots:
            return "未提交，上一轮还在使用这个缓冲区"
        if notify and not self.credits:
            return "等待接收请求，本次推演暂不执行写入"
        if notify:
            self.credits -= 1
        self.slots[slot] = generation
        return "完成，H收到通知" if notify else "完成，H接收CQ没有通知"

    def release(self, slot, generation):
        if slot not in self.slots or self.slots[slot] != generation:
            raise ValueError("缓冲区或轮次不匹配，不能复用")
        del self.slots[slot]

    def repost(self):
        self.credits += 1


def queue_demo():
    receiver = Receiver()

    def attempt(slot, generation, notify):
        result = receiver.write(slot, generation, notify)
        print(f"第{generation}轮 {slot} {result}，剩余名额{receiver.credits}")

    attempt("H0", 7, False)
    attempt("H0", 8, True)
    print("H经单独的控制通道获知并处理完第7轮，回复H0空闲")
    receiver.release("H0", 7)
    attempt("H0", 8, True)
    attempt("H1", 9, True)
    print("H补回一个接收请求")
    receiver.repost()
    attempt("H1", 9, True)


def link(size_mib, rate_gbps, time_us):
    """单向一条链路，十进制Gb/s或GB/s，消息大小用二进制MiB。"""
    size = positive(size_mib) * MIB
    limit = positive(rate_gbps) / 8
    measured = size / (positive(time_us) * 1000)
    return {
        "floor_ms": size / (limit * 1e6),
        "GBps": measured,
        "Gbps": measured * 8,
        "ratio": measured / limit,
    }


def ring(ranks, layout="grouped", size_mib=64, time_us=4194.304):
    """单通道、单向、等分的教学环。每块只跟踪一个位置，所有位置算法相同。"""
    if ranks not in RANKS or type(ranks) is not int:
        raise ValueError(f"总进程数只支持{RANKS}")
    if layout not in ("grouped", "alternating"):
        raise ValueError("布局只能是grouped或alternating")
    size = positive(size_mib) * MIB
    if not size.is_integer() or int(size) % ranks:
        raise ValueError("消息必须能按整字节均分成每个进程一块")
    chunk = int(size) // ranks
    half = ranks // 2
    nodes = "A" * half + "H" * half if layout == "grouped" else "AH" * half
    # 进程r的初始输入每个位置为r+1。所有发送必须先读本轮开始时的值。
    buffers = [[rank + 1] * ranks for rank in range(ranks)]
    trace = []
    sent = [0] * ranks
    cross = {"AH": 0, "HA": 0}
    for phase in ("reduce-scatter", "all-gather"):
        for step in range(ranks - 1):
            messages = []
            for src in range(ranks):
                dst = (src + 1) % ranks
                block = (src - step + (phase == "all-gather")) % ranks
                messages.append((src, dst, block, buffers[src][block]))
            for src, dst, block, value in messages:
                sent[src] += chunk
                edge = nodes[src] + nodes[dst]
                if edge in cross:
                    cross[edge] += chunk
                if phase == "reduce-scatter":
                    buffers[dst][block] += value
                else:
                    buffers[dst][block] = value
            trace.append((phase, step + 1, tuple(row[0] for row in buffers)))
    answer = ranks * (ranks + 1) // 2
    if any(row != [answer] * ranks for row in buffers):
        raise ArithmeticError("没有在所有进程得到逐块求和结果")
    elapsed_ns = positive(time_us) * 1000
    return {
        "nodes": nodes, "trace": trace, "sum": answer,
        "chunk_bytes": chunk, "sent_bytes": sent, "cross_bytes": cross,
        "algbw": size / elapsed_ns, "busbw": sent[0] / elapsed_ns,
        "cross_gbps": cross["AH"] * 8 / elapsed_ns,
    }


def training_step(a_ms, h_ms, tail_ms, batch=64):
    """两组同起点，各自算到最后一次同步。尾部只算到齐后无法重叠的部分。"""
    a_ms, h_ms, tail_ms = map(positive, (a_ms, h_ms, tail_ms))
    total = max(a_ms, h_ms) + tail_ms
    return {"a_wait": max(h_ms - a_ms, 0), "h_wait": max(a_ms - h_ms, 0),
            "step_ms": total, "samples_s": positive(batch) * 1000 / total}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode")
    modes.add_parser("queues", help="第7至9轮的缓冲区和接收请求")
    for key in ("link", "ring"):
        sub = modes.add_parser(key)
        sub.add_argument("--mib", type=positive, default=64)
        sub.add_argument("--time-us", type=positive, default=4194.304)
        sub.add_argument("--gbps", type=positive, default=200, help="每方向一条链路的Gb/s")
        if key == "ring":
            sub.add_argument("--ranks", type=int, choices=RANKS, default=16)
            sub.add_argument("--layout", choices=("grouped", "alternating"), default="grouped")
            sub.add_argument("--trace", action="store_true")
    step = modes.add_parser("step")
    step.add_argument("--a-ms", type=positive, default=40)
    step.add_argument("--h-ms", type=positive, default=24)
    step.add_argument("--tail-ms", type=positive, default=12)
    ns = parser.parse_args(argv)
    if ns.mode is None:
        for args in (["queues"], ["link"], ["ring", "--ranks", "4", "--trace"], ["step"]):
            main(args)
        return
    print("仅为教学推演，未访问任何设备。")
    if ns.mode == "queues":
        queue_demo()
    elif ns.mode == "link":
        d = link(ns.mib, ns.gbps, ns.time_us)
        print(f"线速下限 {d['floor_ms']:.8f} ms，单向 {d['GBps']:.3f} GB/s = "
              f"{d['Gbps']:.2f} Gb/s，占线速 {d['ratio']:.1%}")
        if d["ratio"] > 1 + 1e-12:
            print("超过题设单向链路上限，复查单位、计时边界、方向与端口数量。")
    elif ns.mode == "ring":
        try:
            d = ring(ns.ranks, ns.layout, ns.mib, ns.time_us)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"环 {d['nodes']}，每块 {d['chunk_bytes'] / MIB:g} MiB，每个进程发出 "
              f"{d['sent_bytes'][0] / MIB:g} MiB，逐块求和结果 {d['sum']}")
        if ns.trace:
            for phase, i, values in d["trace"]:
                print(f"{phase} 第{i}轮后，各进程第0块的值 {values}")
        print(f"algbw {d['algbw']:.3f} GB/s，busbw {d['busbw']:.3f} GB/s")
        print(f"A向H合计 {d['cross_bytes']['AH'] / MIB:g} MiB，"
              f"需要 {d['cross_gbps']:.2f} Gb/s，反向同量")
        if d["cross_gbps"] > ns.gbps * (1 + 1e-12):
            print("超过题设单向链路上限。检查环、跨机路径和计时假设，不能据此断言NCCL实际用了这个环。")
    else:
        d = training_step(ns.a_ms, ns.h_ms, ns.tail_ms)
        print(f"A等 {d['a_wait']:g} ms，H等 {d['h_wait']:g} ms，"
              f"每步 {d['step_ms']:g} ms，全局批量64，{d['samples_s']:.2f} 样本/秒")


if __name__ == "__main__":
    main()
