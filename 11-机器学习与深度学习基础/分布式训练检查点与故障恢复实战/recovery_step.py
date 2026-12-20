"""用CPU比较一次Adam更新。各路数据在同一进程内串行计算，不做真实分布式通信。"""
from copy import deepcopy


def main():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit('请用已有PyTorch的Python环境运行此例。') from exc

    def fresh():
        w = torch.tensor([0.0, 0.0], dtype=torch.float64, device='cpu', requires_grad=True)
        return w, torch.optim.Adam([w], lr=0.01)

    def errors(w, start):
        # 每条等长序列用一个回归样本代替，只保留序号和权重。没有随机层。
        i = torch.arange(start, start + 16, dtype=w.dtype, device=w.device)
        x = (i % 23 - 11) / 11
        y = 0.7 * x + 0.2 + (i % 17 - 8) / 40
        return (w[0] * x + w[1] - y).square()

    def update(w, opt, start, dp):
        # 每行是一个微批，每列是一路。每路先累积局部均值梯度，再跨路求平均。
        opt.zero_grad(set_to_none=True)
        rows = errors(w, start).reshape(-1, dp)
        gradients = []
        for lane in range(dp):
            local = rows[:, lane].mean()
            grad, = torch.autograd.grad(local, w, retain_graph=(lane + 1 < dp))
            gradients.append(grad)
        w.grad = torch.stack(gradients).mean(0)
        loss = rows.detach().mean().item()
        opt.step()
        state = opt.state[w]
        return dict(loss=loss, step=int(state['step']), weight=w.detach().clone(),
                    grad=w.grad.clone(), m=state['exp_avg'].clone(), v=state['exp_avg_sq'].clone())

    # 先合批算1200次更新。固定学习率、等长序列，样本之间互不依赖。
    w, opt = fresh()
    for step in range(1200):
        opt.zero_grad(set_to_none=True)
        errors(w, 16 * step).mean().backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    # 深拷贝使后续更新无法改写内存快照。只在更新边界保存。
    saved = dict(weight=w.detach().clone(), adam=deepcopy(opt.state_dict()), cursor=19200)
    if int(opt.state[w]['step']) != 1200 or not all(
            opt.state[w][k].abs().max() > 0 for k in ('exp_avg', 'exp_avg_sq')):
        raise AssertionError('尚未生成有效的Adam历史')

    print('PyTorch', torch.__version__, 'CPU FP64')
    print('saved_step=1200 cursor=19200')
    ref = update(w, opt, saved['cursor'], 4)
    print(f"continuous dp=4 micro=4 step={ref['step']} loss={ref['loss']:.12f}")

    for name in ('restored', 'reset_adam', 'wrong_cursor'):
        w, opt = fresh()
        with torch.no_grad():
            w.copy_(saved['weight'])
        if name != 'reset_adam':
            opt.load_state_dict(deepcopy(saved['adam']))
        start = 19232 if name == 'wrong_cursor' else saved['cursor']
        got = update(w, opt, start, 2)
        diff = {k: (got[k] - ref[k]).abs().max().item() for k in ('weight', 'grad', 'm', 'v')}
        print(f"{name} dp=2 micro=8 start={start} step={got['step']} loss={got['loss']:.12f}")
        print('  ' + ' '.join(f'{k}_max_abs={x:.6e}' for k, x in diff.items()))
        if name == 'restored':
            if got['step'] != ref['step'] or abs(got['loss'] - ref['loss']) > 1e-12:
                raise AssertionError('恢复后的步数或损失不符')
            for k in diff:
                torch.testing.assert_close(got[k], ref[k], rtol=0, atol=1e-12)
        elif name == 'reset_adam':
            # 前向和梯度都对，Adam的第一次更新仍会偏离第1201次更新。
            if (got['step'] != 1 or got['loss'] != ref['loss']
                    or diff['grad'] > 1e-12 or diff['weight'] <= 1e-12):
                raise AssertionError('没有复现Adam状态丢失')
        elif abs(got['loss'] - ref['loss']) <= 1e-12 or diff['weight'] <= 1e-12:
            raise AssertionError('没有复现错用预取位置')


if __name__ == '__main__':
    main()
