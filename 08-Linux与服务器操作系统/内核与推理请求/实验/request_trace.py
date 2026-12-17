"""合成八卡推理时间线。单位为微秒，不采集、不连接任何设备。"""
import argparse

WAITS = (500, 2000, 8000)
PREVIOUS = (0, 10000, 15000)
EXTRA = (0, 4000)
CASES = {
    'base': (2000, 10000, 0, 0),
    'early': (500, 10000, 0, 0),
    'late': (8000, 10000, 0, 0),
    'admit': (2000, 10000, 4000, 0),
    'rank': (2000, 10000, 0, 4000),
}


def replay(wait=2000, previous=10000, admission=0, straggler=0):
    """前一批占用到previous。一个分片晚到会推迟本例唯一的同步点。"""
    if any(type(x) is not int or x < 0 for x in (wait, previous, admission, straggler)):
        raise ValueError('请输入非负整数微秒')
    running = 800 + wait
    read = running + 200
    tokens = read + 2000
    engine = tokens + 1000
    picked = engine + admission
    submit = picked + 500
    # 本例假设命令在一次提交结束时对设备可见，所有分片共享输入就绪时刻。
    start = max(previous, submit)
    compute = start + 200
    arrivals = [compute + 4000] * 8
    arrivals[7] += straggler
    joined = max(arrivals)
    prefill = joined + 2000
    result = prefill + 400
    framed = result + 400
    sent = framed + 400
    return dict(wake=800, running=running, read=read, tokens=tokens, engine=engine,
                picked=picked, submit=submit, previous=previous, start=start,
                compute=compute, arrivals=arrivals, joined=joined, prefill=prefill,
                result=result, framed=framed, sent=sent, queued=start-submit,
                idle=start-previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=(*CASES, 'all'), nargs='?', default='all')
    args = parser.parse_args()
    print('场景       上CPU  引擎收到  提交完  设备开始  同步就绪  发送返回  提交后等  单位ms')
    for name, settings in CASES.items():
        if args.case in ('all', name):
            event = replay(*settings)
            keys = ('running', 'engine', 'submit', 'start', 'joined', 'sent', 'queued')
            print(f'{name:<7}' + ''.join(f'{event[k]/1000:8.1f}' for k in keys))


if __name__ == '__main__':
    main()
