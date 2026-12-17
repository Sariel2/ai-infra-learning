"""两台八卡机上的单副本更新推演。只算教学情景，不连接集群。"""
import argparse

FREE = (4, 8)
TARGETS = ('prefer', 'only')
POLICIES = ('surge', 'gap')
CASES = ('ok', 'device', 'volume', 'cni', 'probe', 'route', 'empty')
STEPS = ('筛选与绑定', '节点分配设备', '模型卷可用', '沙箱网络', '应用与就绪', '新连接到新版', '有效首段')
HINTS = (
    '对照每台节点的可分配量与已申请量。整卡申请不能跨节点拼接。',
    '调度绑定只确定机器。核对设备健康、节点准入和插件分配结果。',
    '按这个Pod的挂载检查节点事件，PVC已绑定仍不足以证明挂载完成。',
    '先确认沙箱和CNI ADD。应用还没启动时，查不到模型日志很正常。',
    '对齐容器启动、探针结果和Pod条件，区分启动超时与就绪失败。',
    '分别核对端点条件、调用方节点的转发规则与新连接实际去向。',
    '确认请求落在新版，再检查首个非空白文本事件，不能拿响应头代替。',
)


def replay(free=4, target='prefer', policy='surge', fault='ok'):
    """初始H机被r1占满。gap按旧组全部释放后的截面推演。"""
    if free not in FREE or target not in TARGETS or policy not in POLICIES or fault not in CASES:
        raise ValueError('未知的练习条件')
    overlap = policy == 'surge'
    remaining = {'A': free, 'H': 0 if overlap else 8}
    # 两机都满足时，假设其他得分相同，H机在偏好项胜出。
    possible = [n for n in ('H', 'A')
                if remaining[n] >= 8 and (target != 'only' or n == 'H')]
    node = possible[0] if possible else ''
    records = []

    def snapshot(text):
        passed = len(records)
        if passed < 5:
            continuity = '旧版仍有一个可用副本' if overlap else '旧版已退出，目前没有可用副本'
        elif passed == 5:
            continuity = '新版已可用，旧版可能缩减，调用路径仍未证实'
        else:
            continuity = '已确认新连接到新版，需另查存量连接'
        return dict(free=remaining, feasible=possible, node=node, evidence=records,
                    passed=passed, finding=text, continuity=continuity)

    if not possible:
        reason = ('A机有八张余量，但被仅限H机的硬条件排除。' if free == 8
                  else 'A机只有四张余量，H机全被旧版占用。')
        return snapshot(reason + '新版没有可行节点。')
    records.append(f'新版绑定到{node}机。此时还没有具体设备列表。')
    if fault == 'device':
        return snapshot('本次节点准入的设备分配失败。只分析这一个Pod，后续补建另看。')
    records.append('本例节点侧已选出八个健康整卡设备，等待之后交给容器。')
    if fault == 'volume':
        return snapshot('PVC已绑定，节点侧发布模型卷迟迟没有完成。')
    records.append('节点为本Pod准备好卷路径。是否装载成功仍需看应用。')
    if fault == 'cni':
        return snapshot('沙箱网络的CNI ADD失败，本轮没有进入应用容器启动。')
    records.append('沙箱及网络就绪，后续启动应用容器时交付设备。')
    if fault == 'probe':
        return snapshot('应用已启动，启动探测成功，但就绪探测尚未成功。')
    records.append('本题已观察到新版就绪并被计入可用副本，控制器可以缩减旧组。')
    if fault == 'route':
        return snapshot('新版就绪，调用侧还没有确认到新版的转发路径。不能假定旧版一定还在。')
    records.append('新的连接经服务到达r2，已按匿名请求序号与服务端实例核对。')
    if fault == 'empty':
        return snapshot('已读到成功状态和流结束标志，但没有收到有效的非空白文本事件。')
    records.append('收到本次请求的有效文字，流按约定结束。')
    return snapshot('本次新版生成路径通过。尚未比较答案正确率、长期吞吐和尾延迟。')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--free', type=int, choices=FREE, default=4)
    cli.add_argument('--target', choices=TARGETS, default='prefer')
    cli.add_argument('--policy', choices=POLICIES, default='surge')
    cli.add_argument('--fault', choices=CASES, default='ok')
    args = cli.parse_args()
    result = replay(**vars(args))
    print('安排新版前各节点GPU余量', result['free'])
    for index, record in enumerate(result['evidence']):
        print(index+1, STEPS[index], record)
    print(result['continuity'])
    print(result['finding'])
    if result['passed'] < len(STEPS):
        print('下一项证据', HINTS[result['passed']])
