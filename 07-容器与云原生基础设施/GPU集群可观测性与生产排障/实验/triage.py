"""八个独立的纸面现场。只读合成数据，与promtool的规则断言分开。"""
import argparse
import json


def incident(label, place, chapter, alarm, interval, trend, control, start, question, options,
             answer, observed, limit, verify):
    return dict(label=label, place=place, chapter=chapter, alarm=alarm, interval=interval,
                charts=[trend,control], start=start, question=question, options=options,
                answer=answer, observed=observed, limit=limit, verify=verify)


CASES = {
    'missing':incident('一张卡消失','A机 · 采集视图',3,'CourseGPUInventoryShort',30,
        ['有效UUID数','张',[8,8,7,7,7,7,7,7,7,7]],
        ['抓取状态','up',[1,1,1,1,1,1,1,1,1,1]],
        '图中只剩七张卡。目标仍能返回成功，四卡微调没有报错。',
        '哪条证据最能缩小范围？',
        ['先调低告警阈值','比对同一时刻原始端点和入库标签','只看本小时最高温度'],1,
        'Exporter的原文有八个UUID，驱动也能读到八张。只有入库样本缺少甲卡。一项新过滤条件误把带旧Pod标签的记录丢弃。',
        '目前定位到样本处理。up为1只证明抓取成功，不能证明八个设备的每个字段都被保存。',
        '在隔离配置中只撤去该过滤条件，原来的八个UUID全部出现。再带回条件可复现缺口。核对业务和设备健康后再交班。'),
    'xid':incident('共同上游异常','A机 · 整卡节点',7,'CourseXidObserved',15,
        ['驱动可见设备','张',[8,7,7,7,7,7,7,7,7,7]],
        ['A7最近Xid','编号',[0,79,None,None,None,None,None,None,None,None]],
        '第15秒仍读到最近的79号错误。随后连这条序列也消失，不能把后面的空白填成零。',
        '先把第13秒的驱动事件对到哪里？',
        ['故障前总线映射和同一路径下的其他设备','汇总所有卡的错误编号','等Xid自动归零'],0,
        '第12秒上游端口甲记录致命PCIe异常，同一分支的一块网卡也失去联系。第13秒A7报79，第14秒插件标记不健康。',
        '可以定位到共同路径异常。还不能确定需要更换哪一个部件，持续失联时也不能用告警消失证明恢复。',
        '先保护已有任务，阻止新分配。由硬件负责人沿共同上游取证，恢复后逐项核对驱动、插件、实际分配、计算与通信。'),
    'first':incident('首字慢了','H机 · 在线推理',4,'CourseVllmSlowFirstToken',30,
        ['超过一秒的观测比例','%',[1,2,3,6,8,11,12,12,12,12]],
        ['等待队列','条',[0,1,3,6,8,11,13,15,15,16]],
        '五分钟观测100次，88次在一秒内收到首词元。总吞吐还在上升，短问题却开始长时间等待。',
        '怎样验证是不是长输入集中到达造成排队？',
        ['用总体P95减排队P95','仅比较GPU利用率','固定短请求和长输入总量，只改到达节奏'],2,
        '相同短问题在三种条件下等待40、1050、80毫秒。三个条件分别为单独运行、长输入集中到达、相同长输入错峰。预填充为90、100、95毫秒。',
        '额外等待集中在首次调度前。错峰能改善本次队列压力，尚不能证明所有超时都由这个因素造成。',
        '在受控时段比较同一批请求的及时交付、取消、失败与吞吐。继续沿同一次请求复核客户端首次见字。'),
    'stream':incident('最后才见字','H机 · 网关与客户端',4,'外部合成探测',30,
        ['客户端首段','毫秒',[31,32,31,52,52,52,52,52,52,52]],
        ['上游首段','毫秒',[30,31,30,30,30,30,30,30,30,30]],
        '用户在结束时才看到全部文字。服务端首段观测平稳，两张曲线是两处各自计时的结果。',
        '哪一项能区分生成慢和下游攒包？',
        ['按两处不同的零点直接相减','比较同一网关上读齐与写出该事件的时刻','只确认HTTP状态码'],1,
        '同一次转发中，网关在自己时钟的第32毫秒读齐第一段，第50毫秒才交给下游套接字。两处相隔18毫秒。',
        '这一段等待发生在网关的两个观测点之间。还要区分缓冲、压缩和下游反压。',
        '固定相同SSE字节，比较逐段交付和合并交付。检查客户端事件边界，核对首字和结束时刻，不用HTTP 200代替。'),
    'memory':incident('微调重启','A机 · 四卡LoRA',8,'CourseContainerOOM',15,
        ['容器主机内存','GiB',[22,24,25,27,28,29,31.4,None,18,21]],
        ['单卡可见空闲显存','GiB',[6,6,6,6,6,6,6,None,8,6]],
        '微调第三轮中断。主机内存上限32GiB，最后一次采到31.4GiB。进程上次退出码137。',
        '最先找哪一组直接证据？',
        ['Pod身份、终止原因和内存组事件','另一台机器的KV使用率','更换卡型后再观察'],0,
        '同一容器的最近终止原因为OOMKilled，内存组的oom_kill增加。内核记录的受害者与训练进程一致，限制来自该内存组。',
        '证据支持主机侧局部内存超限。监控点之间仍可能出现更高峰值。设备各剩几GiB解释不了这次退出。',
        '只把预取因子从2降到1，固定批量和输入，穿过原来失败的长样本。复验主机峰值、吞吐、重启与下一轮检查点。'),
    'late':incident('训练变慢（一）','双机 · 十六个进程',5,'步时偏离基线',15,
        ['完整更新','毫秒',[180,180,180,220,220,220,220,220,220,220]],
        ['末位到达后至归约完成','毫秒',[10,10,10,10,10,10,10,10,10,10]],
        '8号在第100毫秒准备好，现在要到第200毫秒才完成归约。末位成员到达后的尾段一直只有10毫秒。',
        '哪一份记录更有用？',
        ['先把所有NCCL内核耗时求和','先关掉整个集群的通信优化','查最后到达者的取数和反向计算'],2,
        '第5号进程处理了更长的一批样本。最后就绪时刻从150毫秒推迟到190毫秒。归约完成从160推迟到200毫秒。',
        '增加的40毫秒出现在最后成员就绪之前。仅凭8号的等待时间不能认定网络变慢。',
        '在同一批样本上改变分组方法，比较各成员到达差、通信尾段、总步时与有效样本吞吐。'),
    'fabric':incident('训练变慢（二）','双机 · 十六个进程',5,'步时偏离基线',15,
        ['完整更新','毫秒',[180,180,180,220,220,220,220,220,220,220]],
        ['末位到达后至归约完成','毫秒',[10,10,10,50,50,50,50,50,50,50]],
        '同样从180变成220毫秒。最后就绪的成员仍在第150毫秒到达，目标训练网卡流量却下降了。',
        '先验证哪件事？',
        ['只要初始化里出现Socket就结案','核对实际数据通道和两端生效配置','把所有等待归给较慢的GPU'],1,
        '跨机训练数据通道实际使用Socket。两端发现遗留的NCCL_NET限制。相同大消息的算法带宽从16GB/s降为4GB/s。',
        '增加的40毫秒出现在最后成员到达以后。还要验证选路与步时变化是否随同一变量出现。',
        '隔离复验中重新初始化，确认数据通道回到IB，带宽和步时恢复。重复旧条件后问题重现，定位本例启动配置。'),
    'stall':incident('训练卡住','双机 · 第860步',6,'CourseTrainNoProgress',15,
        ['最久未更新','秒',list(range(0,211,15))],
        ['仍在上报的进程','个',[16]*15],
        '所有进程仍有进度记录，但最旧的时间戳一直不变。第135秒首次超过120秒，第195秒满足一分钟等待。',
        '16个成员都在，还应比较什么？',
        ['同一组的操作序号、类型和参数','只看哪台机器先超时','只看作业有几个Pod'],0,
        '同一进程组第411次操作均已完成。第412次，13号走入异常分支提交广播，其余十五个进程提交归约。',
        '成员数完整不代表执行了相同的集合操作。延长超时无法修复这次调用错位。',
        '修正异常分支，重放能走到该分支的合成数据。核对全员的下一次集合操作、优化器更新和新保存的状态。')
}


def report(key, stage=3):
    item=CASES[key]
    if stage not in (1,2,3):
        raise ValueError('请选择阶段1、2或3')
    lines=[item['label']+' · '+item['place'],item['alarm'],item['start']]
    for name,unit,values in item['charts']:
        lines.append(f"{name}（{unit}，间隔{item['interval']}秒）  "+
                     ' '.join('缺' if value is None else str(value) for value in values))
    lines.append(item['question'])
    lines.extend(str(i+1)+'  '+text for i,text in enumerate(item['options']))
    if stage>=2:
        lines.extend(['应先看第'+str(item['answer']+1)+'项',item['observed']])
    if stage==3:
        lines.extend([item['limit'],item['verify']])
    return '\n'.join(lines)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list',action='store_true')
    parser.add_argument('--case',choices=CASES,default='missing')
    parser.add_argument('--stage',type=int,choices=[1,2,3],default=1)
    parser.add_argument('--json',action='store_true')
    args=parser.parse_args()
    if args.list:
        for key,case in CASES.items():
            print(key,case['label'])
    elif args.json:
        print(json.dumps(CASES[args.case],ensure_ascii=False,indent=2))
    else:
        print(report(args.case,args.stage))
