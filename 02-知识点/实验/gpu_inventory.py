"""K03八卡盘点。默认只读教学样本，--live只查询本机。"""

import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import NamedTuple, Optional


FIELDS = "index,name,memory.total,memory.free,driver_version,mig.mode.current"
UNKNOWN = "未知"


class Card(NamedTuple):
    index: int
    name: str
    total: Optional[int]
    free: Optional[int]
    driver: str
    mig: str


def example():
    # 手算用的整数和虚构连线，不能据此推断任何一台服务器的规格。
    free = [35840, 18432, 32768, 30720, 35840, 32768, 32768, 32768]
    rows = [f"{i}, NVIDIA A100, 40960, {m}, 555.00, Disabled"
            for i, m in enumerate(free)]
    header = " ".join(f"GPU{i}" for i in range(8))
    matrix = [header + " CPU Affinity NUMA Affinity GPU NUMA ID"]
    for i in range(8):
        links = ["X" if i == j else "NV12" if i // 2 == j // 2
                 else "PHB" if i // 4 == j // 4 else "SYS" for j in range(8)]
        affinity = "0-15 0" if i < 4 else "16-31 1"
        matrix.append(f"GPU{i} {' '.join(links)} {affinity} N/A")
    return "\n".join(rows), "\n".join(matrix)


def parse_cards(raw):
    """只保留本课关心的字段。未知字段、原始错误和标识符不回显。"""
    cards = {}
    for row in csv.reader(raw.splitlines(), skipinitialspace=True, strict=True):
        if not row:
            continue
        if len(row) != 6:
            raise ValueError("CSV列数有误")
        index, name, total, free, driver, mig = (s.strip() for s in row)
        if not re.fullmatch(r"[0-9]{1,4}", index) or int(index) in cards:
            raise ValueError("卡号缺失、重复或无效")
        index = int(index)
        model = re.fullmatch(
            r"(?:NVIDIA )?(A100|H200)(?:[ -](?:SXM4|SXM5|SXM|PCIE|NVL|40GB|80GB|141GB))*",
            name, re.I)
        name = model.group(0) if model else UNKNOWN
        total, free = [int(m) if re.fullmatch(r"[0-9]{1,8}", m) else None
                       for m in (total, free)]
        if total == 0 or (None not in (total, free) and free > total):
            raise ValueError("显存数值不合理")
        if not re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,4}){1,2}", driver):
            driver = UNKNOWN
        if mig not in ("Enabled", "Disabled"):
            mig = UNKNOWN
        cards[index] = Card(index, name, total, free, driver, mig)
    if not cards:
        raise ValueError("未读到设备行")
    return [cards[i] for i in sorted(cards)]


def topology(raw, cards):
    """从topo -m提取GPU矩阵和内存亲和性，忽略网卡、地址和图例。"""
    ids = [f"GPU{c.index}" for c in cards]
    header, result = [], {}
    for line in raw.splitlines():
        if line.lstrip().startswith("Legend"):
            break
        if "CPU Affinity" in line:
            # 将多词列名合并，保留网卡等列占用的位置。
            header = (line.replace("CPU Affinity", "cpu").replace("NUMA Affinity", "numa")
                      .replace("GPU NUMA ID", "gid").split())
            cols = [s for s in header if re.fullmatch(r"GPU[0-9]+", s)]
            if sorted(cols) != sorted(ids):
                return {}
            continue
        fields = line.split()
        if not header or not fields or fields[0] not in ids:
            continue
        label, values = fields[0], fields[1:]
        if len(values) != len(header) or label in result:
            return {}
        data = dict(zip(header, values))
        numa = data.get("numa", "")
        numa = numa if re.fullmatch(r"[0-9]{1,4}", numa) else UNKNOWN
        links = []
        for peer in ids:
            code = data[peer]
            valid = code == "X" if label == peer else re.fullmatch(
                r"NV[1-9][0-9]?|PIX|PXB|PHB|NODE|SYS", code)
            links.append(code if valid else "?")
        result[label] = (links, numa)
    return result


def read_smi(*args):
    try:
        cmd = subprocess.run(["nvidia-smi", *args], capture_output=True, timeout=10,
                             encoding="utf-8", errors="replace", check=True)
    except (OSError, subprocess.SubprocessError):
        return ""
    return cmd.stdout


def report(cards, matrix, visible, expected):
    print("CUDA_VISIBLE_DEVICES", visible)
    print("卡号  型号  总量MiB  空闲MiB  驱动  MIG")
    for card in cards:
        print(*(UNKNOWN if x is None else x for x in card))
    print(f"查询可见{len(cards)}张卡。卡号和瞬时空闲显存都不能证明已获独占分配。")
    issues = []
    if len(cards) != 8:
        issues.append("与整机8卡预期不同，先核对作业或容器的可见范围。")
    if len({c.name for c in cards} - {UNKNOWN}) > 1:
        issues.append("型号混合，请逐卡核对。")
    if expected and any(expected not in c.name.upper() for c in cards):
        issues.append(f"未能确认所列设备全部为{expected}。")
    if len({c.total for c in cards} - {None}) > 1:
        issues.append("各卡总显存不同，请分别估算。")
    if any(UNKNOWN in c or None in c for c in cards):
        issues.append("存在未知字段，请核实型号、显存、驱动或MIG状态。")
    if any(c.mig == "Enabled" for c in cards):
        issues.append("MIG已开启，按分配到的实例核对显存和算力。")
    if visible == "空字符串":
        issues.append("当前设置会让CUDA看不到设备，核对作业环境。")
    ids = [f"GPU{c.index}" for c in cards]
    print("机内拓扑", *ids, "NUMA亲和节点")
    for label in ids:
        if label in matrix:
            links, numa = matrix[label]
            print(label, *links, numa)
    if len(matrix) != len(cards) or any("?" in row or n == UNKNOWN
                                        for row, n in matrix.values()):
        issues.append("拓扑或NUMA信息缺失、未知或与卡号不符，不能推断连接。")
    for issue in issues:
        print("待核实", issue)
    return 1 if issues else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--live", action="store_true", help="只读查询本机nvidia-smi")
    source.add_argument("--csv", type=Path, help="离线读无表头、无单位的六列CSV")
    parser.add_argument("--topo", type=Path, help="配合--csv读取同次topo -m文本")
    parser.add_argument("--expect", type=str.upper, choices=["A100", "H200"],
                        help="核对这一台机器上预期的GPU系列")
    args = parser.parse_args(argv)
    if args.topo and not args.csv:
        parser.error("--topo只能与--csv一起用")
    if args.live:
        print("本机只读查询，未运行GPU计算。")
        setting = os.environ.get("CUDA_VISIBLE_DEVICES")
        visible = ("未设置" if setting is None else "空字符串" if setting == ""
                   else "已设置，可能筛选设备或重排编号，请核对作业分配")
        raw = read_smi("--query-gpu=" + FIELDS, "--format=csv,noheader,nounits")
        topo = read_smi("topo", "-m") if raw else ""
    elif args.csv:
        print("离线文件，未查询本机。")
        visible = "离线文件无法判断"
        try:
            raw = args.csv.read_text(encoding="utf-8-sig")
            topo = args.topo.read_text(encoding="utf-8-sig") if args.topo else ""
        except (OSError, UnicodeError):
            print("无法读取离线文件，请核对路径、权限及UTF-8编码。")
            return 2
    else:
        print("教学样本，全部数据为虚构值，未查询本机。")
        visible = "未设置（假设）"
        raw, topo = example()
    try:
        cards = parse_cards(raw)
    except (ValueError, csv.Error):
        print("读取失败。检查nvidia-smi是否可用，CSV是否为六列、卡号唯一且显存数值合理。")
        return 2
    return report(cards, topology(topo, cards), visible, args.expect)


if __name__ == "__main__":
    sys.exit(main())
