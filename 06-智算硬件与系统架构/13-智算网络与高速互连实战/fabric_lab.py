"""按独立rail复算端口和单向分片下限。仅处理合成值，不探测设备。"""
import argparse
import json
from math import isfinite

NODES = (2, 32, 128)
RATES = (100, 200, 400)
FAULTS = ("none", "slow", "spine")


def calculate(nodes=2, rate=200, fault="slow", size=512):
    """八口全部参与。每个发送节点把指定MiB同时发给一个无竞争的目标。"""
    if nodes not in NODES or rate not in RATES or fault not in FAULTS:
        raise ValueError("请使用课内的节点数、端口速率和故障类型")
    if fault == "spine" and nodes != 128:
        raise ValueError("只有128台跨叶组网才使用脊交换机")
    if not isinstance(size, (float, int)) or not isfinite(size) or not 1 <= size <= 4096:
        raise ValueError("单台数据量应在1到4096MiB之间")
    leaves, spines = {2: (0, 0), 32: (1, 0), 128: (4, 2)}[nodes]
    # 八条独立rail。两台时每条只需一条直连链路。
    links = 8 * (1 if nodes == 2 else nodes)
    uplinks = 8 * nodes if spines else 0
    # 一台脊退出后，同一叶的32个发送者公平分用剩余16条等速上行。
    # 只有第八条rail受影响，假设跨叶置换流量完全均匀，转发表已经收敛。
    rates = [float(rate)] * 8
    if fault != "none":
        rates[-1] /= 2
    # MiB转比特，Gb/s转每毫秒比特。两种分法均不计启动、排队、重排。
    work = size * 2**20 * 8 / 1e6
    parts = []
    for i, speed in enumerate(rates):
        parts.append(dict(rail=i+1, speed=speed, equal_mib=size/8,
                          weighted_mib=size*speed/sum(rates),
                          equal_ms=work/8/speed, weighted_ms=work/sum(rates)))
    return dict(nodes=nodes, rate=rate, fault=fault, size=size, leaves=leaves*8,
                spines=spines*8, edge_links=links, uplinks=uplinks,
                switch_ports=(links if leaves else 0)+2*uplinks,
                total_gbps=sum(rates), healthy_ms=work/(8*rate), parts=parts,
                fixed_ms=max(p["equal_ms"] for p in parts), balanced_ms=work/sum(rates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, choices=NODES, default=2)
    parser.add_argument("--rate", type=int, choices=RATES, default=200, help="每个计算口的Gb/s")
    parser.add_argument("--fault", choices=FAULTS, default="slow", help="正常、末路减半、末路一台脊退出")
    parser.add_argument("--size", type=float, default=512, help="每台要发送的MiB")
    args = parser.parse_args()
    try:
        print(json.dumps(calculate(**vars(args)), indent=2))
    except ValueError as error:
        parser.error(str(error))
