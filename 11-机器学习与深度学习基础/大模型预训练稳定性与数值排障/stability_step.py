"""在CPU上对照八次独立的单步实验，定位首次出现非有限值的观测点。"""
import argparse
import json
import math

TOKENS = [0, 1, 0, 1, 0, 1, 0, 1, 0]
INITIAL = [[0.0, 4.0], [4.0, 0.0]]
LR = 0.1
CASES = {
    'clean': '每个位置预测下一个词元',
    'same_position': '误把输入本身当成目标',
    'one_bad': '只有第0个位置误用输入当目标',
    'fp16': '分数乘20000，转FP16再转FP32',
    'bf16': '分数乘20000，转BF16再转FP32',
    'backward_inf': '在损失上加根号下的零参数，反向时导数无穷大',
    'large_raw': '损失乘1000，不裁剪',
    'large_clipped': '损失乘1000，按总范数1裁剪',
}


def targets(name):
    if name not in CASES:
        raise ValueError('未知实验')
    if name == 'same_position':
        return TOKENS[:-1]
    y = TOKENS[1:]
    if name == 'one_bad':
        y[0] = TOKENS[0]
    return y


def number(value):
    # 标准JSON不接受非有限数。仅在写报告时将其记为字符串。
    x = value.detach().item()
    return x if math.isfinite(x) else str(x)


def run(torch, name):
    y = targets(name)
    w = torch.tensor(INITIAL, device='cpu', dtype=torch.float64, requires_grad=True)
    before = w.detach().clone()
    opt = torch.optim.SGD([w], lr=LR)
    x = torch.tensor(TOKENS[:-1], device='cpu')
    target = torch.tensor(y, device='cpu')
    result = dict(experiment=CASES[name], targets=y, first_nonfinite=None, checks={},
                  grad_norm=None, clip_limit=1.0 if name == 'large_clipped' else None,
                  grad_norm_after=None, stepped=False)

    def check(stage, value):
        # 各观测点按计算顺序登记。位置从0起，标量的下标是空列表。
        data = value.detach()
        mask = ~torch.isfinite(data)
        fault = None
        if mask.any():
            index = mask.nonzero()[0].tolist()
            fault = dict(index=index, value=number(data[tuple(index)]))
            if result['first_nonfinite'] is None:
                result['first_nonfinite'] = dict(stage=stage, **fault)
        result['checks'][stage] = fault

    check('weights', w)
    logits = w[x]
    check('logits', logits)
    if name in ('fp16', 'bf16'):
        # 只模拟一次格式转换。交叉熵在FP32上算，不要求CPU支持半精度交叉熵。
        scaled = logits * 20000
        check('scaled_logits', scaled)
        dtype = torch.float16 if name == 'fp16' else torch.bfloat16
        logits = scaled.to(dtype).float()
        check('cast_logits', logits)
    result['first_logits'] = [number(v) for v in logits[0]]

    # 即使转换已溢出，也只在此隔离实验中观察损失如何变化，不让坏值进入更新。
    ce = torch.nn.functional.cross_entropy(logits, target)
    loss = ce
    if name == 'backward_inf':
        loss = ce + w[0, 0].sqrt()
    if name in ('large_raw', 'large_clipped'):
        # 故意改变目标的尺度。这里没有AMP反缩放。
        loss = ce * 1000
    result.update(ce=number(ce), loss=number(loss))
    check('ce', ce)
    check('loss', loss)

    if result['first_nonfinite'] is None:
        loss.backward()
        check('gradient', w.grad)
        norm = w.grad.norm()
        result['grad_norm'] = number(norm)
        check('grad_norm', norm)
    if result['first_nonfinite'] is None:
        if result['clip_limit'] is not None:
            torch.nn.utils.clip_grad_norm_([w], result['clip_limit'], error_if_nonfinite=True)
        norm = w.grad.norm()
        result['grad_norm_after'] = number(norm)
        check('grad_norm_after', norm)
    if result['first_nonfinite'] is None:
        opt.step()
        result['stepped'] = True
    else:
        opt.zero_grad(set_to_none=True)
    check('weights_after', w)
    result['max_weight_change'] = number((w.detach() - before).abs().max())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=tuple(CASES), help='只看一种实验，默认输出全部八种')
    args = parser.parse_args(argv)
    try:
        import torch
    except ImportError as exc:
        raise SystemExit('请用已有PyTorch的Python环境运行此例。') from exc

    names = [args.case] if args.case else CASES
    report = dict(torch_version=torch.__version__, device='cpu', parameter_dtype='float64',
                  tokens=TOKENS, initial=INITIAL, lr=LR,
                  notes='checks中空值表示该观测点全部有限，未执行的阶段不列出。stepped只表示调用过SGD。',
                  cases={name: run(torch, name) for name in names})
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
