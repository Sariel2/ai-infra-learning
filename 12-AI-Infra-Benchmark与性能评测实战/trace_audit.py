"""五种客户端的逐请求对账练习。只读中性教学记录，不连接服务或解析厂商原始文件。"""
import argparse
import json
from pathlib import Path

TOOLS = ('vllm', 'sglang', 'aiperf', 'genai-perf', 'evalscope')
# 冻结一轮四秒计划。每个输入标签代表一份预先核对过的合成输入和生成配置。
PLAN = {'A': (0, 'math-v1'), 'B': (400, 'list-v1'),
        'C': (800, 'story-v1'), 'D': (1200, 'qa-v1')}
WINDOW_MS, LAG_MS, DEADLINE_MS = 4000, 25, 2500
EVENTS = ('packet_ms', 'reason_ms', 'visible_ms', 'stop_ms', 'done_ms')
FIELDS = {'tool', 'id', 'sample', 'planned_ms', 'sent_ms', 'status', 'end_ms', *EVENTS}
FAULTS = ('missing', 'duplicate', 'late', 'reversed', 'identity', 'overrun')


def demo(fault=None):
    # 相对实发时刻的延迟。把同一批事件复制给五位观察者，仅用于检验统计口径。
    spans = {'A': (70, 200, 600, 820, 900), 'B': (50, None, 500, 1960, 2000),
             'C': (45, None, 200, None, None), 'D': (60, None, 300, 1450, 1500)}
    rows = []
    for tool in TOOLS:
        for key, (start, sample) in PLAN.items():
            events = {k: None if ms is None else start + ms
                      for k, ms in zip(EVENTS, spans[key])}
            timeout = events['done_ms'] is None
            rows.append(dict(tool=tool, id=key, sample=sample, planned_ms=start, sent_ms=start,
                             status='timeout' if timeout else 'ok',
                             end_ms=start + DEADLINE_MS if timeout else events['done_ms'],
                             **events))
    # 故意只改变一份记录，检查程序会不会悄悄把它从分母里抹去。
    if fault == 'missing':
        rows.pop(2)
    elif fault == 'duplicate':
        rows[2] = rows[1].copy()
    elif fault == 'late':
        rows[0]['sent_ms'] = 26
    elif fault == 'reversed':
        rows[0]['visible_ms'] = 150
    elif fault == 'identity':
        rows[0]['sample'] = 'list-v1'
    elif fault == 'overrun':
        rows[3].update(done_ms=4001, end_ms=4001)
    elif fault is not None:
        raise ValueError('未知故障')
    return rows


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('记录内字段重复')
        result[key] = value
    return result


def read_rows(path):
    with path.open(encoding='utf-8') as source:
        for number, line in enumerate(source, 1):
            try:
                yield json.loads(line, object_pairs_hook=unique_fields)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f'第{number}行无法解析为唯一字段的JSON记录') from exc


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate(row):
    require(isinstance(row, dict) and set(row) == FIELDS, '字段缺失或多余')
    tool, key = row['tool'], row['id']
    require(tool in TOOLS and isinstance(key, str) and key in PLAN, '未知工具或编号')
    label = f'{tool}/{key} '
    planned, sample = PLAN[key]
    require(row['sample'] == sample, label + '输入标签不符')
    times = [row[x] for x in EVENTS if row[x] is not None]
    start, end = row['sent_ms'], row['end_ms']
    require(all(type(t) is int for t in [row['planned_ms'], start, end, *times]),
            label + '时刻须为整数毫秒')
    require(row['planned_ms'] == planned, label + '到达计划不符')
    require(0 <= start - planned <= LAG_MS, label + '实际发起偏离计划')
    require(end <= WINDOW_MS, label + '超出窗口')
    timeline = [start, *times, end]
    require(timeline == sorted(timeline), label + '事件时间逆序')
    if any(row[x] is not None for x in EVENTS[1:]):
        require(row['packet_ms'] is not None, label + '缺少首个事件')
    if row['status'] == 'ok':
        require(row['visible_ms'] is not None and row['stop_ms'] is not None
                and row['done_ms'] == end and end - start <= DEADLINE_MS,
                label + '正常结束证据不全或超出截止时间')
    else:
        require(row['status'] == 'timeout' and row['done_ms'] is None
                and end - start == DEADLINE_MS, label + '超时证据不符')
    return tool, key


def audit(rows, first_ms=500):
    require(type(first_ms) is int and first_ms >= 0, '首段上限须为非负整数')
    index = {}
    for row in rows:
        pair = validate(row)
        require(pair not in index, '重复记录 ' + '/'.join(pair))
        index[pair] = row
    missing = [f'{t}/{k}' for t in TOOLS for k in PLAN if (t, k) not in index]
    require(not missing, '缺失记录 ' + ' '.join(missing))
    result, differences = {}, {}
    for tool in TOOLS:
        counts = dict(packet=0, any_text=0, visible=0)
        requests = {}
        for key in PLAN:
            row = index[tool, key]
            start = row['sent_ms']
            def delay(field):
                return None if row[field] is None else row[field] - start

            visible, reasoning = delay('visible_ms'), delay('reason_ms')
            marks = dict(packet=delay('packet_ms'), any_text=reasoning if reasoning is not None else visible,
                         visible=visible)
            end_ms = delay('end_ms')
            finished = row['status'] == 'ok' and end_ms <= 2000
            for name, ms in marks.items():
                counts[name] += int(finished and ms is not None and ms <= first_ms)
            requests[key] = dict(status=row['status'], lag_ms=start - row['planned_ms'],
                                 reason=reasoning, stop=delay('stop_ms'), done=delay('done_ms'),
                                 end_ms=end_ms, **marks)
        result[tool] = dict(requests=requests, counts=counts,
                            goodput=counts['visible'] * 1000 / WINDOW_MS)
    for key in PLAN:
        columns = [result[tool]['requests'][key] for tool in TOOLS]
        changed = [name for name in columns[0] if len({r[name] for r in columns}) > 1]
        if changed:
            differences[key] = changed
    return dict(first_ms=first_ms, window_ms=WINDOW_MS, by_tool=result, differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--example', action='store_true', help='打印合成JSONL')
    group.add_argument('--input', type=Path, help='读取一份教学JSONL')
    group.add_argument('--fault', choices=FAULTS)
    parser.add_argument('--first-ms', type=int, help='首段上限，默认500毫秒')
    args = parser.parse_args()
    if args.example:
        if args.first_ms is not None:
            parser.error('导出示例时不需要首段上限')
        for row in demo():
            print(json.dumps(row))
        return
    try:
        rows = read_rows(args.input) if args.input is not None else demo(args.fault)
        report = audit(rows, 500 if args.first_ms is None else args.first_ms)
    except OSError:
        parser.error('无法读取教学记录')
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
