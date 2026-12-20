"""用三个词元检查派发、回收和反向传播。需要PyTorch，只在CPU上执行。"""


def main():
    try:
        import torch
        from torch.nn.functional import silu
    except ImportError as exc:
        raise SystemExit('请用已有PyTorch的Python环境运行此例。') from exc

    # 采用行向量。x和router固定，三个专家矩阵用同一个发生器依次生成。
    cpu = dict(dtype=torch.float64, device='cpu')
    x = torch.tensor([[1, 0], [0, 1], [1, 1]], **cpu, requires_grad=True)
    router = torch.tensor([[3, 2, 0, -1], [0, 3, 1, -2]], **cpu, requires_grad=True)
    gen = torch.Generator(device='cpu').manual_seed(7)

    def weights(rows, cols):
        w = torch.randn(4, rows, cols, generator=gen, **cpu)
        return (0.5 * w).requires_grad_()

    gate, up, down = weights(2, 3), weights(2, 3), weights(3, 2)
    inputs = (x, router, gate, up, down)

    def expert(e, rows):
        return (silu(rows @ gate[e]) * (rows @ up[e])) @ down[e]

    def reference():
        # 逐词元逐专家。专家编号是离散索引，参与梯度计算的是被选分数。
        answers = []
        for row in x:
            scores = row @ router
            first, second = scores.argsort(descending=True)[:2].tolist()
            p = scores[[first, second]].softmax(dim=0)
            answers.append(p[0] * expert(first, row) + p[1] * expert(second, row))
        return torch.stack(answers)

    def grouped(stop_router=False):
        scores, ids = (x @ router).topk(2, dim=1)
        p = scores.softmax(dim=1)
        if stop_router:
            p = p.detach()  # 反例。只切断分数路径，保留专家路径。
        counts = torch.bincount(ids.flatten(), minlength=4).tolist()
        order = torch.sort(ids.flatten(), stable=True).indices
        inverse = order.argsort()
        rows = x[torch.div(order, 2, rounding_mode='floor')]  # 原份号0和1都属于第0个词元，以此类推。
        chunks = rows.split(counts)
        results = [expert(e, block) for e, block in enumerate(chunks) if len(block)]
        restored = torch.cat(results, dim=0)[inverse].reshape(3, 2, 2)
        y = (p.unsqueeze(-1) * restored).sum(dim=1)
        if not stop_router:
            print('top2', ids.tolist(), 'counts', counts)
            print('order', order.tolist(), 'inverse', inverse.tolist())
        return y

    def backward(y):
        loss = y.square().sum() / 2
        grads = torch.autograd.grad(loss, inputs, allow_unused=True)
        return loss.item(), grads

    def compare(name, a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)
        print(f'{name} max_abs={(a.detach() - b.detach()).abs().max().item():.3e}')

    print('PyTorch', torch.__version__, 'CPU FP64')
    ref, out = reference(), grouped()
    compare('output', ref, out)
    _, expected = backward(ref)
    loss, actual = backward(out)
    print(f'loss={loss:.12f}')
    for name, a, b in zip(('input', 'router', 'gate', 'up', 'down'), expected, actual):
        if a is None or b is None or b.abs().max().item() == 0:
            raise AssertionError(f'{name}缺少有效梯度')
        compare('grad_' + name, a, b)
    if any(g[3].count_nonzero().item() for g in actual[2:]) or actual[1][:, 3].count_nonzero().item():
        raise AssertionError('未选中的专家3或对应路由列收到非零梯度')
    print('expert3_grad=0 router_col3_grad=0')

    # 前向、损失、专家参数梯度仍然相同，但路由没有梯度，输入少了一项。
    broken = grouped(stop_router=True)
    compare('detached_output', out, broken)
    broken_loss, wrong = backward(broken)
    delta = (wrong[0] - actual[0]).abs().max().item()
    if broken_loss != loss or wrong[1] is not None or not delta > 1e-12:
        raise AssertionError('未复现预期的路由梯度断开')
    for a, b in zip(actual[2:], wrong[2:]):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)
    print(f'detached_router_grad=None input_grad_change={delta:.6e}')


if __name__ == '__main__':
    main()
