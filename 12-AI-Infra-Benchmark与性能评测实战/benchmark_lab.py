"""两版本同负载的离线教学实验。只读本地文件，零依赖，不发送请求。"""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

LABELS = ('baseline', 'new')
META = ('run', 'model', 'hardware', 'workload', 'window_ms', 'count', 'questions', 'release')
REQUEST = ('run', 'release', 'id', 'sent_ms', 'input_tokens', 'status', 'first_ms', 'end_ms', 'output_tokens')
QUESTION = ('run', 'release', 'id', 'critical', 'correct')


def demo():
    # 每180毫秒一次，最后一条在17.82秒发出。慢请求放在窗口中间。
    versions, requests, questions = [], [], []
    for label in LABELS:
        versions.append(('example', 'model-A', 'same-host', 'fixed', 20000, 100, 100, label))
        for i in range(100):
            row = ('example', label, i, i * 180, 1024)
            if i >= 98:
                result = ('timeout', '', 2000, 0)
            elif label == 'baseline':
                result = ('ok', 400, 1200, 100) if i < 90 else ('ok', 650, 1500, 100)
            elif i < 8:
                result = ('ok', 300, 2300, 120)
            elif i < 23:
                result = ('ok', 580, 1000, 120)
            else:
                result = ('ok', 300, 1000, 120)
            requests.append(row + result)
            # 两版都对76道，互有8道独对，最后8道都错。质量题与压测流量独立。
            correct = i < 84 if label == 'baseline' else 8 <= i < 92
            questions.append(('example', label, i, int(i < 20), int(correct)))
    return [(META, versions), (REQUEST, requests), (QUESTION, questions)]


FILES = ('runs.csv', 'requests.csv', 'quality.csv')


def export_demo(root):
    root.mkdir(parents=True, exist_ok=False)
    for name, (fields, rows) in zip(FILES, demo()):
        with (root / name).open('x', encoding='utf-8', newline='') as fp:
            writer = csv.writer(fp)
            writer.writerows([fields, *rows])


def load_rows(root):
    if root is None:
        return [[dict(zip(fields, map(str, row))) for row in rows] for fields, rows in demo()]
    result = []
    for name, fields in zip(FILES, (META, REQUEST, QUESTION)):
        with (root / name).open(encoding='utf-8-sig', newline='') as fp:
            reader = csv.DictReader(fp)
            if reader.fieldnames != list(fields):
                raise ValueError(name + ' 表头与模板不同')
            records = list(reader)
            if any(None in r or None in r.values() for r in records):
                raise ValueError(name + ' 列数不符')
            result.append(records)
    return result


def number(x):
    if not x.isascii() or not x.isdecimal():
        raise ValueError('要求非负整数')
    return int(x)


def quantile(xs, p):
    # 最近秩法。没有成功样本时，P95缺失。
    return sorted(xs)[math.ceil(p * len(xs) / 100) - 1] if xs else None


def grouped(rows, run, count):
    out = {label: {} for label in LABELS}
    for row in rows:
        label, i = row['release'], number(row['id'])
        if row['run'] != run or label not in out or i in out[label] or i >= count:
            raise ValueError('批次、版本或编号错误，或存在重复行')
        out[label][i] = row
    if any(len(part) != count for part in out.values()):
        raise ValueError('缺行，不能只上报成功记录')
    return out


def evaluate(data, first_limit=500, end_limit=2000):
    runs, requests, questions = data
    if min(first_limit, end_limit) <= 0:
        raise ValueError('时限必须为正')
    if len(runs) != 2 or {r['release'] for r in runs} != set(LABELS):
        raise ValueError('需要基线和新版各一份清单')
    a, b = runs
    if any(not a[k].strip() or a[k] != b[k] for k in META[:-1]):
        raise ValueError('两份清单条件不同或未填，先分组再测')
    window, n, q = [number(a[k]) for k in ('window_ms', 'count', 'questions')]
    if not min(window, n, q):
        raise ValueError('窗口和样本量须为正')
    req = grouped(requests, a['run'], n)
    answers = grouped(questions, a['run'], q)
    summary = {}
    for label in LABELS:
        latencies, total, valid, good = [], 0, 0, 0
        failures = Counter()
        for i, row in req[label].items():
            base = req['baseline'][i]
            if any(row[k] != base[k] for k in ('sent_ms', 'input_tokens')):
                raise ValueError('两版请求负载不同')
            sent, length, end, size = [number(row[k]) for k in
                                      ('sent_ms', 'input_tokens', 'end_ms', 'output_tokens')]
            if length == 0 or not end or sent + end > window:
                raise ValueError('输入长度、时间异常或存在未结算请求')
            first = number(row['first_ms']) if row['first_ms'] else None
            if first is not None and first > end:
                raise ValueError('首段晚于结束')
            if row['status'] in ('timeout', 'error', 'broken', 'truncated'):
                failures[row['status']] += 1
                continue
            if row['status'] != 'ok' or first is None or not size:
                raise ValueError('未知状态或成功记录缺项')
            latencies.append(first)
            total += size
            if first <= first_limit and end <= end_limit:
                good += 1
                valid += size
        summary[label] = dict(attempts=n, ok=len(latencies), failures=dict(failures),
                              p95_ms=quantile(latencies, 95), p99_ms=quantile(latencies, 99),
                              output_tps=total * 1000 / window, valid_tokens=valid,
                              pass_count=good, goodput=good * 1000 / window)
    lost, gained, critical = [], [], []
    for i in range(q):
        old, new = [answers[k][i] for k in LABELS]
        if old['critical'] != new['critical'] or any(
            x not in ('0','1') for x in (old['critical'], old['correct'], new['correct'])):
            raise ValueError('质量题分组不同或标签非法')
        if old['correct'] > new['correct']:
            lost.append(i)
            if old['critical'] == '1':
                critical.append(i)
        elif old['correct'] < new['correct']:
            gained.append(i)
    for label in LABELS:
        summary[label]['correct'] = sum(int(row['correct']) for row in answers[label].values())
    reasons = []
    if summary['new']['ok'] < summary['baseline']['ok']:
        reasons.append('成功数下降')
    if summary['new']['pass_count'] < summary['baseline']['pass_count']:
        reasons.append('达标吞吐下降')
    if critical:
        reasons.append('关键题退步')
    if len(lost) > len(gained):
        reasons.append('质量总分下降')
    if not all(summary[k]['pass_count'] for k in LABELS):
        reasons.append('至少一版无达标请求')
    return dict(window_ms=window, first_limit_ms=first_limit, end_limit_ms=end_limit,
                result=summary, questions=q, lost=lost, gained=gained, critical_lost=critical,
                reasons=reasons, verdict='暂停复核' if reasons else '进入下一轮验证')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--export', type=Path, help='生成一份新样本目录，已有目录保留')
    mode.add_argument('--input', type=Path, help='按样本格式读取三张脱敏表')
    parser.add_argument('--first-ms', type=int, default=500)
    parser.add_argument('--end-ms', type=int, default=2000)
    parser.add_argument('--gate', action='store_true', help='发现回归时返回状态码1')
    args = parser.parse_args()
    if min(args.first_ms, args.end_ms) <= 0:
        parser.error("时限必须为正")
    try:
        if args.export is not None:
            export_demo(args.export)
        report = evaluate(load_rows(args.input or args.export), args.first_ms, args.end_ms)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(args.gate and bool(report['reasons']))


if __name__ == '__main__':
    sys.exit(main())
