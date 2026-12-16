"""Offline byte accounting. No probes, GPU libraries, interfaces or network I/O."""
import argparse
from dataclasses import dataclass
from math import isfinite

MIB = 1 << 20
GB = 10**9
SIZE = 64 * MIB


def positive(x):
    if type(x) not in (int, float) or not isfinite(x) or x <= 0:
        raise ValueError("速率须为正的有限数值")
    return x


def pcie_gbs(gen, lanes):
    """One direction after line coding, before packet overhead, in decimal GB/s."""
    if (type(gen) is not int or gen not in (4, 5)
            or type(lanes) is not int or lanes not in (1, 2, 4, 8, 16)):
        raise ValueError("本题只讨论Gen4或Gen5的合法宽度")
    return {4: 16, 5: 32}[gen] * lanes * (128 / 130) / 8


@dataclass(frozen=True)
class Segment:
    name: str
    gbs: float
    messages: int

    def __post_init__(self):
        positive(self.gbs)
        if type(self.messages) is not int or self.messages <= 0:
            raise ValueError("经过该段的消息数须为正整数")

    @property
    def ms(self):
        return SIZE * self.messages / self.gbs / GB * 1000


def path_limits(pairs=1, lanes=16, port_gbps=200, shared_gbps=None):
    """Each pair has independent endpoint links. Only the optional uplink is shared."""
    if type(pairs) is not int or not 1 <= pairs <= 8:
        raise ValueError("每端选1至8个独立卡口组合")
    links = [
        Segment("A端每对设备的PCIe", pcie_gbs(4, lanes), 1),
        Segment("每对端口间的网络", positive(port_gbps) / 8, 1),
        Segment("H端每对设备的PCIe", pcie_gbs(5, 16), 1)
    ]
    if shared_gbps is not None:
        links.append(Segment("全部同向流量共享上行", positive(shared_gbps) / 8, pairs))
    return links


def bound(links):
    # A necessary bound. The links are allowed to overlap; this is not a latency prediction.
    return max(seg.ms for seg in links)


def staged_ms(chunks=1, send_copy=24, network=25, recv_copy=24):
    """Equal slices, three serial stages, independent engines, no launch overhead.
    All three rates are assumed *effective* rates in GB/s. They are not link ratings.
    """
    if type(chunks) is not int or chunks <= 0 or chunks > 4096 or SIZE % chunks:
        raise ValueError("请使用能等分64MiB的1至4096个分块")
    nbytes = SIZE // chunks
    costs = [nbytes / positive(speed) / GB * 1000 for speed in (send_copy, network, recv_copy)]
    free = [0.0] * len(costs)
    for _ in range(chunks):
        ready = 0.0
        for i, cost in enumerate(costs):
            ready = max(free[i], ready) + cost
            free[i] = ready
    return ready


def host_traffic(src_staged, dst_staged):
    """Logical host-buffer reads plus writes, not memory-controller measurements."""
    if type(src_staged) is not bool or type(dst_staged) is not bool:
        raise ValueError("暂存选项须为布尔值")
    return 2 * SIZE * (src_staged + dst_staged)


def main():
    cli = argparse.ArgumentParser(description="离线计算64MiB直传的下限和单对主机中转的理想流水时间")
    cli.add_argument("--pairs", type=int, default=1, help="各有独立卡和端口的发送接收对数")
    cli.add_argument("--a-lanes", type=int, default=16, help="例题中A端Gen4链路的实际宽度")
    cli.add_argument("--port-gbps", type=float, default=200, help="每对贯通路径的网络上限，Gb/s")
    cli.add_argument("--shared-gbps", type=float, help="同向公用上行上限，Gb/s，省略代表各对独立")
    args = cli.parse_args()
    try:
        links = path_limits(args.pairs, args.a_lanes, args.port_gbps, args.shared_gbps)
    except ValueError as exc:
        cli.error(str(exc))
    print("题一 纸面直传 | 每对同向各64MiB | 未采集设备数据")
    for seg in links:
        print(f"{seg.name} {seg.gbs:.3f} GB/s | {seg.messages * 64} MiB | {seg.ms:.6f} ms")
    print(f"全部传完至少 {bound(links):.6f} ms。忽略额外开销，不能当作实测。")
    print("题二 固定一对，单独假设主机两次复制各24GB/s，网络有效25GB/s")
    print("此题不沿用题一的参数。三段各用独立资源，分块间允许重叠。")
    for n in (1, 2, 4, 16):
        print(f"{n}块 每块{64//n}MiB | {staged_ms(n):.6f} ms")
    print("双端中转的逻辑主存读写合计", host_traffic(True, True)//MIB, "MiB")


if __name__ == "__main__":
    main()
