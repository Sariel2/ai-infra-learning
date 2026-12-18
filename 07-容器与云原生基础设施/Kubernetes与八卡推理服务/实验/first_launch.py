"""从首次提交走到集群外客户端。全部是可手算的教学记录，程序不联网。"""
import argparse
import json

SCENES = {
    'normal': 'H机接下首个副本',
    'alternate': '改由A机承接',
    'quota': '配额只剩四张',
    'split': '两边各剩四张',
    'cni': '沙箱接网失败',
    'route': '网关找错路径',
    'buffer': '网关攒到最后才发',
}


def capacity(case):
    return {'A': 8 if case == 'alternate' else 4, 'H': 4 if case in ('alternate', 'split') else 8}


def replay(case='normal'):
    """每行只表示该时刻已取到的凭据。时间顺序是这次取样的结果。"""
    if case not in SCENES:
        raise ValueError('未知练习')
    spare = capacity(case)
    events = []

    def add(key, ms, chapter, owner, title, proof, question, *, blocked=False):
        events.append(dict(key=key, ms=ms, chapter=chapter, owner=owner, title=title,
                           proof=proof, question=question, blocked=blocked))

    add('apply', 0, 1, 'kubectl', '拆开同一份清单',
        '命名空间infra-lab中准备创建lesson。一个Deployment管进程副本，一个Service管稳定入口。两者各发一次应用请求。',
        '两次写入能分别成功吗？先查每个API的返回值。')
    add('store', 40, 2, 'API Server · etcd', '两次写入分别成功',
        '服务端应用通过检查，两个对象分别持久化。客户端看到两次201。模型和容器镜像都不在etcd里。',
        '只知道两个目标已保存。现在查部署控制器管理的副本组。')
    add('rs', 120, 3, 'Controller Manager', '副本组要一个Pod',
        'Deployment控制器通过API创建ReplicaSet，目标副本数为1。副本组控制器观察到还缺一个Pod，按模板申请创建。',
        '有副本组也可能没有Pod。检查这次创建是否被准入阶段拒绝。')
    if case == 'quota':
        add('quota', 180, 3, 'API Server', '命名空间配额不够',
            '副本组的创建事件显示FailedCreate。命名空间只余4个整卡请求单位，Pod要8个。两台节点的余量尚未参与判断。',
            '先核对ResourceQuota与已申请量。此刻调度器拿不到这个Pod。', blocked=True)
        return events

    add('pod', 180, 3, 'ReplicaSet控制器', '第一个Pod出现了',
        '创建成功。Pod属于刚才的副本组，修订为r1，申请8个GPU单位，节点名仍为空。',
        '调度器会把两台机器的余量相加吗？')
    feasible = [node for node, count in spare.items() if count >= 8]
    if not feasible:
        add('split', 260, 4, 'Scheduler', '合计八张，单机仍不足',
            '两个节点各剩4张。已存在的Pod处于Pending，未绑定，调度事件提示资源不足。',
            '比较配额实验。两个故障都说卡不够，只有这里能找到等待调度的Pod。', blocked=True)
        return events

    node = feasible[0]  # 本组样本恰有一个可行节点，偏好权重不影响选择。
    add('bound', 260, 4, 'Scheduler', '申请绑定到'+node+'机',
        f'逐台过滤后只剩{node}机。绑定请求成功，读回Pod的spec.nodeName对应{node}机。调度余量已扣除8张。',
        '节点名只能证明去向。哪八个设备交给应用，要看本机的记录。')
    add('device', 430, 7, 'kubelet · GPU Device Plugin', '选出八个设备',
        'kubelet接纳Pod时，设备管理器选定八个健康设备。插件的Allocate成功返回容器所需配置，节点保存分配结果。',
        '还没有运行应用。下一步核对模型卷和沙箱。')
    add('volume', 2300, 6, 'kubelet · CSI', '模型卷准备就绪',
        '本次同步已等到卷可用，节点侧能为该Pod提供只读权重路径。卷的准备可能更早就在进行。',
        '即使卷可用，运行时仍需成功创建Pod沙箱。')
    if case == 'cni':
        add('cni_error', 2900, 8, 'containerd · CNI', '沙箱网络未就绪',
            '这轮RunPodSandbox返回网络配置失败。刚才的设备分配仍有记录，应用容器尚未启动。',
            '按同一Pod身份核对沙箱尝试与CNI错误。不能据此判定显卡故障，也不能假设八张卡已经释放。', blocked=True)
        return events
    add('net', 2900, 8, 'containerd · CNI', 'Pod有了网络地址',
        '这次运行时创建沙箱，CNI插件链完成接口、地址和路由配置。Pod取得地址。',
        '有地址时能否接模型请求？先看应用进程是否已经启动。')
    add('run', 4200, 5, 'kubelet · 容器运行时', '启动vLLM进程',
        '应用容器拿到只读模型目录与设备配置，入口执行vllm serve。此刻才开始核对进程可见的设备。',
        '容器Running可能还在加载模型，不能把这个时刻记作可用。')
    add('ready', 92200, 9, 'vLLM · kubelet', '启动与就绪探测通过',
        '八个并行成员已初始化通信、加载权重并预热。本次启动探针和就绪探针先后成功，API中Pod Ready为真。',
        'Ready是后端条件。哪个节点上的转发规则已经跟上了？')
    add('slice', 92400, 8, 'EndpointSlice控制器', '端点已标为就绪',
        '读回lesson对应的EndpointSlice，端点指向这个Pod，ready为真，端口8000。本例只展示首次看到可用端点的时刻。',
        '网关在A机，还需确认它使用的本机转发规则。')
    add('rules', 92800, 8, 'A机 · kube-proxy', '服务路径可以转发',
        'A机的iptables规则已包含本次后端。网关从集群内用lesson.infra-lab的80端口建连，目的地址可改写到Pod的8000端口。',
        '外部客户仍需单独的HTTPS入口。清单创建的ClusterIP没有配置域名或证书。')
    add('request', 93000, 8, '外部客户端 · HTTPS网关', '发出第一条业务请求',
        '外部客户端向既有入口发起流式文本补全。A机网关终止TLS并核验调用权限，随后通过独立上游连接转发。',
        '从现在开始计本次请求耗时。要找的是完整且非空的文字事件。')
    if case == 'route':
        add('route_error', 93012, 8, '网关 · vLLM', '上游返回404',
            '请求记录显示网关误保留了额外的路径前缀，后端收到的路径与/v1/completions不符。健康探测仍然成功。',
            '核对转发前后路径和实际返回404的组件，再考虑是否需要检查后端。', blocked=True)
        return events
    add('headers', 93012, 9, '外部客户端', '收到HTTP响应头',
        '第12毫秒已读到200。此时还没有解析出非空文字事件。',
        '下一步等完整的事件边界。只收到保活注释或半个汉字都不能停表。')
    buffered = case == 'buffer'
    add('text', 93052 if buffered else 93031, 9, '外部客户端', '读到第一个“好”',
        ('上游在第31毫秒已经交出完整文字，网关攒到第52毫秒才下发。' if buffered else
         '客户端在第31毫秒拼出第一个有文字的完整事件。') +
        '对照请求标识与后端记录，确认这一次由'+node+'机的r1回答。',
        '首段已交付，还要单独检查结束原因和流结束标记。')
    add('done', 93052, 9, '外部客户端', '本次流正常结束',
        '客户端已依次读到结束原因和[DONE]。' + (
            '同一批字节可同时含文字和结束事件。首段多等21毫秒，总耗时没有改变。' if buffered else
            '本次首段31毫秒，流结束52毫秒。首次提交到看见文字共93.031秒。'),
        '一次成功只说明这次请求走通。要看第二次更新是否有足够卡位，继续做发布实验。')
    return events


def snapshot(case='normal'):
    """从动作生成每一步可观察到的状态，浏览器与命令行用同一份数据。"""
    rows = replay(case)
    free = capacity(case)
    state = dict(node='', device=0, pod='未创建', endpoint='未确认', client='尚未发起')
    request = None
    for row in rows:
        key = row['key']
        if key == 'pod':
            state.update(pod='等待调度')
        elif key == 'bound':
            selected, = [n for n in free if free[n] >= 8]
            free[selected] -= 8
            state.update(node=selected, pod='已绑定')
        elif key == 'device':
            state.update(device=8, pod='已接纳')
        elif key == 'net':
            state.update(pod='沙箱就绪')
        elif key == 'run':
            state.update(pod='运行中')
        elif key == 'ready':
            state.update(pod='已就绪')
        elif key == 'slice':
            state.update(endpoint='端点就绪')
        elif key == 'rules':
            state.update(endpoint='规则已更新')
        elif key == 'request':
            request = row['ms']
            state.update(client='等待响应')
        elif key in ('headers', 'text', 'done', 'route_error'):
            state['client'] = {'headers':'响应头', 'text':'首段文字', 'done':'流结束',
                               'route_error':'路径不符'}[key]
        row.update(state, free=free.copy(), elapsed=None if request is None else row['ms']-request)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=tuple(SCENES), default='normal')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    trace = snapshot(args.case)
    if args.json:
        print(json.dumps(trace, ensure_ascii=False, indent=2))
    else:
        print(SCENES[args.case], '· 合成记录')
        for row in trace:
            print(f"{row['ms']/1000:7.3f}s  {row['owner']}  {row['title']}")
        print(trace[-1]['proof'])
        print(trace[-1]['question'])
