"""只处理合成证据，离线对照Docker、八卡执行和应用返回。"""
import argparse
import json

DEVICES = ('all', '4')
TP = (4, 8)
FILES = ('full', 'missing')
FAULTS = ('ok', 'image', 'hook', 'cuda', 'oom', 'port', 'empty')
STEPS = (
    '创建容器', '匹配GPU申请', '启动入口进程', '并行组与计算',
    '装载权重', '准备缓存与预热', '从宿主机访问', '验证生成',
)
CHECKS = (
    '先核对守护进程和本地镜像引用。此时没有本次启动的工作进程。',
    '核对保存的设备申请以及守护进程注册了哪些处理逻辑。',
    '查运行时首条错误、入口和退出时间。启动过的进程也可能已经退出。',
    '对照每个组内序号、进程使用的逻辑设备和本机实际设备，再查首次同步结果。',
    '按本次挂载逐个核对索引引用的文件，区分权重文件数和并行进程数。',
    '对齐组内存限制、内核事件、退出进程与显存分配记录。',
    '分别从容器内部、宿主机发布端口核对监听位置和返回的模型名。',
    '核对同一次请求的模型名、候选文本、生成计数及终止原因。保留设备侧对应记录。',
)


def check_reply(body):
    """只判定练习约定的非流式、单结果文本补全响应，不保留正文。"""
    if not isinstance(body, dict) or body.get('model') != 'lesson':
        return False
    rows = body.get('choices')
    usage = body.get('usage')
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(usage, dict):
        return False
    row = rows[0]
    count = usage.get('completion_tokens')
    return (isinstance(row, dict) and isinstance(row.get('text'), str)
            and bool(row['text'].strip()) and row.get('finish_reason') in ('stop', 'length')
            and type(count) is int and count > 0)


def replay(devices='all', tp=8, files='full', fault='ok'):
    """每步仅使用题设给出的证据。多故障时，后面未观察的步骤一律留空。"""
    if devices not in DEVICES or type(tp) is not int or tp not in TP or files not in FILES or fault not in FAULTS:
        raise ValueError('超出教学组合')
    requested = -1 if devices == 'all' else 4
    visible = 8 if devices == 'all' else 4
    evidence = []
    ranks = []

    def stop(stage, reason):
        if len(evidence) != stage:
            raise ValueError('证据顺序不一致')
        return dict(passed=stage, evidence=evidence, finding=reason, ranks=ranks)

    if fault == 'image':
        return stop(0, '当前守护进程找不到指定镜像，禁止拉取。未得到本次创建的ID。')
    evidence.append(f'创建成功。容器保存的设备申请数量为{requested}。')
    if fault == 'hook':
        return stop(1, '已有ID。按旧式钩子路径，守护进程启动时没有注册满足GPU能力的处理逻辑。')
    evidence.append('守护进程已匹配NVIDIA设备实现，运行规范登记了启动前钩子。')
    evidence.append('运行时任务已启动。入口进程运行过，模型尚未证明就绪。')
    if visible < tp:
        return stop(3, f'仅允许单机整卡、一进程一卡。进程可见{visible}张，TP需要{tp}张，无法完成这份映射。')
    if fault == 'cuda':
        return stop(3, f'管理查询可列出{visible}张卡，首次计算初始化失败，尚无完整并行组证据。')
    ranks = list(range(tp))
    evidence.append(f'进程可见{visible}张。{tp}个组内序号对应{tp}张不同的卡，设备计算与组通信检查通过。')
    if files == 'missing':
        return stop(4, '配置文件可读。绑定目录缺少索引引用的第3个权重文件。')
    evidence.append('四个权重文件齐全，工作进程均已报告本轮装载完成。')
    if fault == 'oom':
        return stop(5, '预热期间主机内存组发生OOM。内核记录指向本服务的工作进程，该组的oom_kill增加1。')
    evidence.append('缓存准备和预热已完成。容器内部健康检查成功。')
    if fault == 'port':
        return stop(6, '应用只监听容器回环地址。容器内可达，经桥接网络从宿主机发布点访问失败。')
    evidence.append('宿主机18000端口可达，健康检查成功，模型列表包含lesson。')
    response = dict(model='lesson', choices=[dict(text='' if fault == 'empty' else '4',
                                                finish_reason='stop')],
                    usage=dict(completion_tokens=1))
    if not check_reply(response):
        return stop(7, 'HTTP成功，返回的文本为空。还需查终止原因、生成参数与原始输出处理。')
    evidence.append('模型名匹配，补全有非空文字且生成计数为正，收到约定的结束原因。')
    return stop(8, f'合成请求通过，题设中本组使用{tp}张卡。不能据此判断吞吐或每卡负载。')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--devices', choices=DEVICES, default='all')
    cli.add_argument('--tp', type=int, choices=TP, default=8)
    cli.add_argument('--files', choices=FILES, default='full')
    cli.add_argument('--fault', choices=FAULTS, default='ok')
    args = cli.parse_args()
    result = replay(**vars(args))
    for i, label in enumerate(STEPS):
        if i < result['passed']:
            detail = result['evidence'][i]
        elif i == result['passed']:
            detail = result['finding']
        else:
            detail = '没有后续证据'
        print(f'{i+1} {label}　{detail}')
    if result['passed'] == len(STEPS):
        print(result['finding'])
    else:
        print('下一步　' + CHECKS[result['passed']])
    print('本例已核对的组内序号', json.dumps(result['ranks']))


if __name__ == '__main__':
    main()
