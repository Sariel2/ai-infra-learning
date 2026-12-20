"""标准库离线重放。只生成合成记录，不启动进程组、GPU或网络通信。"""
import argparse
import json


WORLD = 16
COMMITTED = 400
SEQ = 73
CASES = {
    'clean': '对照，所有人提交0',
    'flag': '甲，11号提交1，所有人收到相同决定',
    'exit': '乙，11号在调用前退出',
    'broadcast': '丙，11号在同一序号改用广播',
}
STATES = {
    'complete': '第400次更新后的完整状态',
    'no_optimizer': '缺少优化器历史',
    'no_rng': '缺少随机状态',
}


def records(name):
    """所有成员都完成了72。分开保存本地检查、退出证据与下一次调用。"""
    if name not in CASES:
        raise ValueError('未知场景')
    rows = []
    for rank in range(WORLD):
        bad = rank == 11 and name != 'clean'
        exited = bad and name == 'exit'
        op = 'BROADCAST' if bad and name == 'broadcast' else 'MAX'
        call = None if exited else dict(group='ddp', seq=SEQ, op=op, dtype='int32', count=1)
        rows.append(dict(rank=rank, host='A100' if rank < 8 else 'H200', local_rank=rank % 8,
                         local_bad=int(bad), confirmed_exit=exited, call=call))
    return rows


def analyze(rows):
    """按已知成员和调用约定重放。只有全员匹配时才模拟一次成功归约。"""
    members = {r['rank']: r for r in rows}
    if len(rows) != WORLD or set(members) != set(range(WORLD)):
        raise ValueError('需要同一次尝试中16个不同成员的检查记录')
    expected = dict(group='ddp', seq=SEQ, op='MAX', dtype='int32', count=1)
    missing, mismatched, bad, exited = [], [], [], []
    for rank in range(WORLD):
        row = members[rank]
        if row['local_bad'] not in (0, 1):
            raise ValueError('本地标记只能是0或1')
        if row['local_bad']:
            bad.append(rank)
        if row['confirmed_exit']:
            if row['call'] is not None:
                raise ValueError('调用前已退出与提交记录互相矛盾')
            exited.append(rank)
        if row['call'] is None:
            missing.append(rank)
        elif row['call'] != expected:
            mismatched.append(rank)

    # 本题异常只发生在一个进程。多处异常不能靠进程号或跨机日志时间排先后。
    result = dict(first_bad_rank=bad[0] if len(bad) == 1 else None, local_bad_ranks=bad,
                  rank11=members[11], expected=expected, submitted=WORLD - len(missing),
                  missing=missing, confirmed_exits=exited, mismatched=mismatched,
                  last_common=SEQ - 1, group_max=None)
    if missing:
        result['decision'] = 'stop_missing'
    elif mismatched:
        result['decision'] = 'stop_mismatch'
    else:
        flag = max(row['local_bad'] for row in rows)
        result.update(last_common=SEQ, group_max=flag, decision='reject' if flag else 'continue_checks')
    return result


def replay(cursor, state):
    """每个进程一条样本。只核对重放前提，不能据此宣布第401次更新成功。"""
    if state not in STATES or type(cursor) is not int or cursor < 0:
        raise ValueError('请核对恢复状态与样本序号')
    expected = COMMITTED * WORLD
    return dict(cursor=cursor, state=state, description=STATES[state],
                rank11_sample=cursor + 11, cursor_delta=cursor - expected,
                can_replay=(cursor == expected and state == 'complete'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=tuple(CASES), help='单独查看一个通信场景')
    args = parser.parse_args(argv)
    names = [args.case] if args.case else CASES
    cases = {name: dict(description=CASES[name], **analyze(records(name))) for name in names}
    start = COMMITTED * WORLD
    checks = [replay(cursor, state) for cursor in [start, start + WORLD] for state in STATES]
    report = dict(simulation=True, committed=COMMITTED, attempt=COMMITTED + 1, world_size=WORLD,
                  notes='group_max为空表示没有可信的全组结果。1表示一致拒绝，0表示可以继续后续检查。重放也需另行验收。',
                  cases=cases, replay=checks)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
