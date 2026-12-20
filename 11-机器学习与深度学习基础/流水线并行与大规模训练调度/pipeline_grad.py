"""只在CPU重放两段间的梯度传递。没有进程组、通信或并发计时。"""


def main():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit('请用已有PyTorch的Python环境运行此例。') from exc

    def array(data):
        return torch.tensor(data, device='cpu', dtype=torch.float64)

    # 八个位置，按两行切一批。把交替出现的两个填充位排除在损失之外。
    x = array([[1, 0], [0, 1], [2, 1], [1, 2], [-1, 0], [1, -1], [0, 2], [2, 0]])
    target = array([1, -1, 2, 0, 0, 1, -2, 0])
    keep = array([1, 1, 1, 0, 1, 1, 1, 0])
    left = array([[0.5, -0.25, 0.75], [0.25, 0.5, -0.5]]).requires_grad_()
    right = array([1.0, -0.5, 0.25]).requires_grad_()
    masks = keep.reshape(4, 2)
    print('PyTorch', torch.__version__, 'CPU FP64')
    print('valid', masks.sum(1).int().tolist(), 'total', int(keep.sum()))

    def first(rows):
        return (x[rows] @ left).tanh()

    def loss_sum(h, rows):
        return (((h @ right) - target[rows]).square() * keep[rows]).sum()

    # 一次前向和一次反向，中间没有切断自动微分图。
    all_rows = slice(None)
    h = first(all_rows)
    loss = loss_sum(h, all_rows) / keep.sum()
    ref = torch.autograd.grad(loss, (h, left, right))
    print(f'full_loss={loss.item():.12f}')

    def split(schedule, wrong=False):
        # 延续同一对权重。每次试验清梯度，微批之间只累加，不更新。
        left.grad = right.grad = None
        saved, received = {}, {}
        boundary_grad = torch.empty_like(h)
        total = 0.0
        for op, m in schedule:
            rows = slice(2 * m, 2 * m + 2)
            if op == 'F0':
                saved[m] = first(rows)
            elif op == 'F1':
                # 模拟传送数值，接收端以一个新的叶张量开启自己的计算图。
                leaf = saved[m].detach().clone().requires_grad_()
                denominator = 4 * keep[rows].sum() if wrong else keep.sum()
                part = loss_sum(leaf, rows) / denominator
                received[m] = (leaf, part)
                total += part.item()
            elif op == 'B1':
                leaf, part = received.pop(m)
                part.backward()
                boundary_grad[rows] = leaf.grad
            elif op == 'B0':
                # 与前向相同的微批编号，把第二段传回的梯度交给第一段。
                saved.pop(m).backward(boundary_grad[rows])
        if saved or received:
            raise AssertionError('仍有未反向的微批')
        return total, (boundary_grad, left.grad, right.grad)

    # 列出一种满足依赖的串行执行次序。不同物理段在真实设备上可以并发。
    gpipe = [(op, m) for m in range(4) for op in ('F0', 'F1')]
    gpipe += [(op, m) for m in reversed(range(4)) for op in ('B1', 'B0')]
    alternate = [('F0', 0)]
    for m in range(4):
        if m < 3:
            alternate.append(('F0', m + 1))
        alternate.extend((op, m) for op in ('F1', 'B1', 'B0'))

    for name, order in [('GPipe', gpipe), ('1F1B', alternate)]:
        value, actual = split(order)
        if abs(value - loss.item()) > 1e-12:
            raise AssertionError('微批损失与全批不一致')
        print(f'{name} loss={value:.12f}')
        for label, expected, got in zip(('boundary', 'stage0', 'stage1'), ref, actual):
            torch.testing.assert_close(got, expected, rtol=0, atol=1e-12)
            print(f'  {label} grad_max_abs={(got - expected).abs().max().item():.3e}')

    # 反例只改分母。把每个微批的均值除以4，会给有效位置少的微批过高权重。
    bad_loss, bad = split(alternate, wrong=True)
    err = [(got - expected).abs().max().item() for expected, got in zip(ref, bad)]
    if abs(bad_loss - loss.item()) <= 1e-12 or min(err) <= 1e-12:
        raise AssertionError('本例没有暴露分母错误')
    print(f'wrong_loss={bad_loss:.12f} stage0_grad_error={err[1]:.6e} stage1_grad_error={err[2]:.6e}')


if __name__ == '__main__':
    main()
