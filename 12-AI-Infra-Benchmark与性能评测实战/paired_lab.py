"""基准测试第13、14章。复算一份固定的八对教学计划，不发送请求。"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

import benchmark_lab as single

ORDERS = ('AB', 'BA', 'BA', 'AB', 'BA', 'AB', 'AB', 'BA')
# A、B分别代表旧版与新版。两台机器各自配对。
SAMPLES = {
    'a100': (80, (6, -4, -3, 5, -5, 7, 6, -4)),
    'h200': (90, (6, 4, 7, 3, 5, 7, 4, 4)),
}
HEAD = ('run', 'hardware', 'pair', 'order')
SECONDS = 20
T7 = 2.365  # 仅适用本练习的8对记录、双侧95%区间，按表保留三位小数。


def plan():
    return [(f'{host}-{i:02}', host, str(i), order)
            for host in SAMPLES for i, order in enumerate(ORDERS, 1)]


def make_pair(run, host, index, order):
    base, gains = SAMPLES[host]
    tables = single.load_rows(None)
    runs, requests, questions = tables
    for table in tables:
        for row in table:
            row['run'] = run
    for r in runs:
        r.update(hardware=host, workload='fixed-180ms')
    # 按运行顺序写清单，两个版本在各自的20秒窗口内从零开始计时。
    if order == 'BA':
        runs.reverse()
    for row in requests:
        i = int(row['id'])
        if i >= 98:
            continue
        count = base + (gains[int(index) - 1] if row['release'] == 'new' else 0)
        row.update(first_ms='400' if i < count else '650',
                   end_ms='1200', output_tokens='100')
    for row in questions:
        row['correct'] = str(int(int(row['id']) < 84))
    return tables


def export(root):
    root.mkdir(parents=True, exist_ok=False)
    with (root / 'plan.csv').open('x', encoding='utf-8', newline='') as fp:
        csv.writer(fp).writerows([HEAD, *plan()])
    for item in plan():
        folder = root / item[0]
        folder.mkdir()
        for name, fields, rows in zip(single.FILES, (single.META, single.REQUEST, single.QUESTION),
                                      make_pair(*item)):
            with (folder / name).open('x', encoding='utf-8', newline='') as fp:
                writer = csv.DictWriter(fp, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)


def check_plan(root):
    with (root / 'plan.csv').open(encoding='utf-8-sig', newline='') as fp:
        rows = [tuple(r) for r in csv.reader(fp)]
    if rows != [HEAD, *plan()]:
        raise ValueError('计划与冻结的两机八对顺序不符')
    if {p.name for p in root.iterdir() if p.is_dir()} != {p[0] for p in plan()}:
        raise ValueError('实验目录缺失或混入了未计划的轮次')


def check_pair(item, data):
    run, host, _, order = item
    runs, requests, questions = data
    labels = ['baseline' if c == 'A' else 'new' for c in order]
    if [r['release'] for r in runs] != labels or any(
        (r['run'], r['model'], r['hardware'], r['workload'], r['window_ms'],
         r['count'], r['questions']) != (run, 'model-A', host, 'fixed-180ms', '20000', '100', '100')
        for r in runs
    ):
        raise ValueError('机器、模型、负载、窗口、数量或执行顺序与计划不同')
    report = single.evaluate(data)
    for r in requests:
        if (int(r['sent_ms']) != 180 * int(r['id']) or int(r['input_tokens']) != 1024
                or (r['status'] == 'ok' and int(r['output_tokens']) != 100)):
            raise ValueError('请求到达、输入或成功输出长度与本课计划不同')
    if any(int(r['critical']) != int(int(r['id']) < 20) for r in questions):
        raise ValueError('关键题清单发生变化')
    a, b = [report['result'][label] for label in single.LABELS]
    # 达标数波动交给配对分析，不能用平均值洗掉质量、失败或零交付告警。
    flags = [v for v in report['reasons'] if v != '达标吞吐下降']
    if min(a['ok'], b['ok']) < 98:
        flags.append('成功数低于98')
    return dict(run=run, order=order, baseline=a['pass_count'], new=b['pass_count'],
                delta=(b['pass_count'] - a['pass_count']) / SECONDS, flags=flags)


def summarize(pairs, minimum):
    if len(pairs) != 8 or tuple(p['order'] for p in pairs) != ORDERS:
        raise ValueError('只对冻结的八对样本使用自由度7')
    # 先在整数域求差并按顺序求和，避免零收益被舍入成极小正数。
    d = [p['new'] - p['baseline'] for p in pairs]
    avg, sd = mean(d) / SECONDS, stdev(d) / SECONDS
    se = sd / math.sqrt(len(d))
    low, high = avg - T7 * se, avg + T7 * se
    by_order = {s: mean(v for v, p in zip(d, pairs) if p['order'] == s) / SECONDS
                for s in ('AB', 'BA')}
    reasons = []
    if any(p['flags'] for p in pairs):
        reasons.append('存在单轮质量或交付告警')
    if min(by_order.values()) <= 0 <= max(by_order.values()) and len(set(by_order.values())) > 1:
        reasons.append('分顺序结论不一致，检查预热与残留')
    if sd == 0:
        reasons.append('八对差值完全相同，核对采样与测量精度')
    if low <= minimum:
        reasons.append('区间下界未超过最低收益')
    return dict(pairs=pairs, by_order=by_order, mean=avg, sd=sd, se=se, ci95=[low, high],
                reasons=reasons, next_step='暂停复核' if reasons else '进入容量复测')


def analyze(root=None, minimum=0.15):
    if not math.isfinite(minimum) or minimum < 0:
        raise ValueError('最低收益须为非负有限数')
    if root is not None:
        check_plan(root)
    groups = {k: [] for k in SAMPLES}
    for item in plan():
        run, host, _, _ = item
        try:
            data = single.load_rows(root / run) if root is not None else make_pair(*item)
            groups[host].append(check_pair(item, data))
        except (ValueError, csv.Error, OSError) as exc:
            raise ValueError(f'{run} 需要重查，{exc}') from exc
    return dict(unit='达标请求/秒', minimum=minimum,
                machines={host: summarize(pairs, minimum) for host, pairs in groups.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--input', type=Path, help='按既定计划读取文件夹')
    mode.add_argument('--export', type=Path, help='导出教学记录到新目录')
    parser.add_argument('--minimum', type=float, default=0.15, help='要求超过的每秒达标请求增量')
    parser.add_argument('--gate', action='store_true', help='任一机器需复核时返回1')
    args = parser.parse_args()
    try:
        if not math.isfinite(args.minimum) or args.minimum < 0:
            raise ValueError('最低收益须为非负有限数')
        if args.export is not None:
            export(args.export)
        report = analyze(args.export or args.input, args.minimum)
    except (ValueError, csv.Error, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return int(args.gate and any(m['reasons'] for m in report['machines'].values()))


if __name__ == '__main__':
    sys.exit(main())
