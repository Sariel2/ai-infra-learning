"""课程专用的缩小文件实验。只用Python标准库，主存模拟目标，不接触GPU。"""
import argparse
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

LAYERS, LANES = 48, 8
ROWS, COLS = 64, 32
HEADER = 4096
BLOCK = ROWS * COLS * 2
INDEX = "model.safetensors.index.json"


def name(layer):
    return f"layers.{layer}.weight"


def targets(rank, copies=1):
    if rank not in range(16) or copies not in (1, 2):
        raise ValueError("仅支持16个逻辑进程、一个或两个副本")
    node, lane = divmod(rank, LANES)
    return range(node * 24, node * 24 + 24) if copies == 1 else range(LAYERS), lane


def lower_bound(copies=1, shared=12, local=8, repeat=1):
    """无缓存、两节点公平并行时，只算共享后端与每节点读取。"""
    if copies not in (1, 2) or repeat not in (1, 8) or not (shared > 0 and local > 0):
        raise ValueError("请检查副本、读量与带宽")
    gib = 384 * copies * repeat
    return max(gib / shared, gib / 2 / local)


def pattern(layer):
    # 通过可复算的BF16位模式区分同一层的八个片段。没有真实模型参数。
    return b"".join(struct.pack("<H", 0x3F00 + layer * LANES + i) *
                    (BLOCK // LANES // 2) for i in range(LANES))


def make_files(root):
    """仅写入新目录。每个文件有两个独立的BF16张量。"""
    root.mkdir()
    mapping = {}
    for num in range(24):
        filename = f"part-{num:02}.safetensors"
        desc = {}
        for j in range(2):
            key = name(2*num+j)
            mapping[key] = filename
            desc[key] = dict(dtype="BF16", shape=[ROWS, COLS],
                             data_offsets=[j*BLOCK, (j+1)*BLOCK])
        raw = json.dumps(desc, separators=(",", ":")).encode()
        if len(raw) > HEADER-8:
            raise ValueError("头部过长")
        data = struct.pack("<Q", HEADER-8) + raw.ljust(HEADER-8, b" ")
        (root/filename).write_bytes(data + pattern(num*2) + pattern(num*2+1))
    (root/INDEX).write_text(json.dumps({"metadata":{"total_size":LAYERS*BLOCK},
                                        "weight_map":mapping}, indent=2), encoding="utf-8")


def take(root, mapping, layer, lane):
    """限定教学样本的名称、长度、数据类型和范围。返回文件名、位置和净片段。"""
    key = name(layer)
    filename = mapping[key]
    if filename != f"part-{layer//2:02}.safetensors":
        raise ValueError("索引没有指向本课的文件")
    with (root / filename).open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        if n != HEADER - 8:
            raise ValueError("头部大小不符")
        desc = json.loads(f.read(n))[key]
        begin, end = desc["data_offsets"]
        if (desc["dtype"] != "BF16" or desc["shape"] != [ROWS,COLS]
                or begin != (layer % 2)*BLOCK or end-begin != BLOCK):
            raise ValueError("张量描述不符")
        size = (end-begin)//LANES
        start = 8 + n + begin + lane*size
        f.seek(start)
        piece = f.read(size)
        if len(piece) != size:
            raise ValueError(f"短读，层{layer}分片{lane}")
        return filename, start, piece


def check(root, copies=1, fault="none", trace_rank=11, trace_layer=29):
    """依次模拟各进程。按读入的区间登记归属，再与生成时的内容比对。"""
    if fault not in ("none","duplicate","shift"):
        raise ValueError("不支持的故障")
    if trace_layer not in targets(trace_rank,copies)[0]:
        raise ValueError("所选层不属于该进程，请按课文分配表调整")
    mapping = json.loads((root/INDEX).read_text(encoding="utf-8"))["weight_map"]
    loaded = {}
    sizes, problems = [], []
    for rank in range(16):
        layers, lane = targets(rank, copies)
        total = 0
        for layer in layers:
            affected = rank == 11 and layer == 29
            actual = 2 if fault=="duplicate" and affected else lane
            file, offset, data = take(root, mapping, layer, actual)
            if fault=="shift" and affected:
                # 仅移动内存中的数据，不改变文件或区间，模拟一次内容错误。
                data = data[1:] + data[:1]
            if rank == trace_rank and layer == trace_layer:
                trace = dict(rank=rank, layer=layer, file=file, offset=offset, length=len(data))
            total += len(data)
            group = 0 if copies==1 else rank//LANES
            key = group, layer, actual
            if key in loaded:
                problems.append(f"重复，副本{group}层{layer}分片{actual}")
            loaded[key] = data
        sizes.append(total)
    for group in range(copies):
        for layer in range(LAYERS):
            pieces = []
            for lane in range(LANES):
                part = loaded.get((group,layer,lane))
                if part is None:
                    problems.append(f"缺失，副本{group}层{layer}分片{lane}")
                else:
                    pieces.append(part)
            if len(pieces)==LANES and b"".join(pieces) != pattern(layer):
                problems.append(f"内容不符，副本{group}层{layer}")
    return dict(trace=trace, rank_bytes=sizes, payload_bytes=sum(sizes),
                copies=copies, read_floor_s=lower_bound(copies), problems=problems)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--copies", type=int, choices=[1,2], default=1)
    cli.add_argument("--rank", type=int, choices=range(16), default=11)
    cli.add_argument("--layer", type=int, default=29)
    cli.add_argument("--fault", choices=["none","duplicate","shift"], default="none")
    cli.add_argument("--keep", type=Path, help="保留到指定的新目录，已有目录将拒绝写入")
    args = cli.parse_args()
    try:
        with TemporaryDirectory() as tmp:
            root = args.keep or Path(tmp)/"sample"
            make_files(root)
            result = check(root, args.copies, args.fault, args.rank, args.layer)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 1 if result["problems"] else 0
    except (ValueError, OSError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
