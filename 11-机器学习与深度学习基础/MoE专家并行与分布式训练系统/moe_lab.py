"""离线复算一层MoE的路由份数与有效载荷。仅用标准库，不分配真实激活。"""
import argparse
import math

MIB = 1024 ** 2
ROW_BYTES = 4096 * 2                  # 一个BF16隐藏向量
EXPERT_GRAD = 3 * 4096 * 8192 * 2     # 三个无偏矩阵，每个梯度元素两个字节


def top2(r, t, balanced=False):
    """返回专家编号。两份各传一整行，权重0.75和0.25只参与回收后的加权。"""
    second = 8 + (r + 1) % 8
    if not balanced and r != 0 and t >= 2:
        second = 8
    return r, second


def dispatch(width=8, copies=128, balanced=False):
    """矩阵的行是源卡，列是目的卡。每种位置重复copies次。"""
    if width not in (8, 16) or not isinstance(copies, int) or copies <= 0:
        raise ValueError('本例限EP8或EP16，每种位置至少重复一次')
    matrix = [[0] * width for _ in range(width)]
    experts = [0] * 16
    for source in range(width):
        r = source % 8
        for t in range(4):
            for expert in top2(r, t, balanced):
                target = expert % width
                matrix[source][target] += copies
                experts[expert] += copies
    return matrix, experts


def receive(matrix):
    return [sum(column) for column in zip(*matrix)]


def traffic(matrix):
    """只数前向派发。对角线留在本卡，不收协议开销、填充或索引。"""
    counts = dict(local=0, peer=0, a_to_h=0, h_to_a=0)
    for src, row in enumerate(matrix):
        for dst, n in enumerate(row):
            if src == dst:
                path = 'local'
            elif src // 8 == dst // 8:
                path = 'peer'
            else:
                path = 'a_to_h' if src < 8 else 'h_to_a'
            counts[path] += n * ROW_BYTES
    return counts


def overflow(loads, factor):
    """全组统一的每专家容量。只报告超出的份数，不改派发矩阵。"""
    limit = sum(loads) / len(loads) * factor
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError('容量因子与计算出的容量必须是正的有限数')
    capacity = math.ceil(limit)
    return capacity, sum(max(n - capacity, 0) for n in loads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--balanced', action='store_true', help='保留环形次选，消除专家8的热点')
    parser.add_argument('--capacity-factor', type=float, default=1.0, help='仅估计单机每专家溢出，默认1')
    args = parser.parse_args(argv)
    matrix, experts = dispatch(balanced=args.balanced)
    cards = receive(matrix)
    try:
        capacity, excess = overflow(experts, args.capacity_factor)
    except ValueError as exc:
        parser.error(str(exc))

    print('合成例题，4096个词元，8192份。', 'balanced' if args.balanced else 'hot')
    print('EP8单机派发矩阵，行是源卡，列是目的卡，对角线留在本卡')
    for src, row in enumerate(matrix):
        print(f'{src} |', ' '.join(f'{n:4d}' for n in row))
    for name, loads in [('experts', experts), ('cards', cards)]:
        ratio = max(loads) / (sum(loads) / len(loads))
        print(f'{name}={loads} peak_to_mean={ratio:g}')
    print(f'capacity={capacity} overflow={excess} 仅计数，不丢弃')
    remote = traffic(matrix)['peer'] / MIB
    print(f'EP8 dispatch={remote:g}MiB combine={remote:g}MiB')

    # 两机总词元数保持不变，对每个源r各取一半放在A和H。
    replica, _ = dispatch(8, 64, args.balanced)
    global_matrix, global_experts = dispatch(16, 64, args.balanced)
    if experts != global_experts or sum(receive(replica)) * 2 != sum(experts):
        raise AssertionError('两种布局没有保持同一批路由')
    print('两机每卡256个词元。后面只列单次派发与专家梯度张量，不估算耗时。')
    print(f'EP8×2 cards_per_node={receive(replica)}')
    per_card = 2 * EXPERT_GRAD / MIB
    print(f'EP8×2 dispatch_per_node={traffic(replica)["peer"] / MIB:g}MiB '
          f'cross_dispatch=0MiB expert_grad_per_card={per_card:g}MiB')
    print(f'EP16 cards={receive(global_matrix)}')
    cross = traffic(global_matrix)
    print(f'EP16 A_to_H={cross["a_to_h"] / MIB:g}MiB H_to_A={cross["h_to_a"] / MIB:g}MiB '
          f'within_node_peer={cross["peer"] / MIB:g}MiB expert_grad_per_card={EXPERT_GRAD / MIB:g}MiB')
    print('EP8×2的同号本地卡同步专家梯度。EP16每个专家只有一份。两者都未统计共享参数。')


if __name__ == '__main__':
    main()
