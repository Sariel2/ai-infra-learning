"""双机排班与检查点实验。只计算合成状态，不访问集群、存储或设备。"""
import argparse
import hashlib
import json

SERVICES = ('keep', 'backup')
CHECKS = ('ok', 'kernel', 'network')
GRACES = (40, 45)
FAILURES = ('none', 'restart', 'corrupt', 'missing')
SEATS = {'A': 'LLLLBBBB', 'H': 'IIIIIIII'}
LABELS = {'L': 'LoRA微调', 'B': '离线计算', 'I': '在线推理', '.': '空闲整卡',
          'T': '同步训练', 'X': '设备不可用'}
SAMPLES = 16 * 2 * 2
INTERRUPT = 1240
SECONDS_PER_STEP = 2
PARTS = 4


def checksum(block):
    return hashlib.sha256(block.encode()).hexdigest()


def save(step):
    """每个字符串代表一份状态。教学用四片，不规定真实框架的文件数量。"""
    parts = [f'第{step}步的分片{i}' for i in range(PARTS)]
    return dict(step=step, cursor=step*SAMPLES, data=parts,
                digests=list(map(checksum, parts)), committed=True)


def inspect(item):
    if not item['committed']:
        return '尚未提交'
    if len(item['data']) != PARTS or len(item['digests']) != PARTS:
        return '分片不齐'
    if list(map(checksum, item['data'])) != item['digests']:
        return '内容与清单不符'
    if item['cursor'] != item['step']*SAMPLES:
        return '样本位置不符'
    return '通过'


def newest(items):
    # 可信清单来自同一作业的一次写入，样本顺序固定。
    return max((item['step'] for item in items if inspect(item) == '通过'), default=None)


def replay(service='keep', check='ok', grace=45, failure='none'):
    if any(v not in valid for v,valid in zip((service,check,grace,failure),
            (SERVICES,CHECKS,GRACES,FAILURES))):
        raise ValueError('请使用实验给出的条件')
    rows = []
    cards = SEATS.copy()
    online = 'H机服务'
    transfer = 7 + 5 + 24 + 6
    result = dict(rows=rows, restore=None, replay_steps=None, lost_samples=None,
                  catchup=None, outcome='等待', stop_budget=transfer)

    def add(time, title, explanation, evidence, chapter):
        rows.append(dict(time=time,title=title,explanation=explanation,evidence=evidence,
                         cards=cards.copy(),online=online,chapter=chapter))

    add('提交时', '两个worker各要同机八张卡',
        'H机有一份在线推理。A机微调和离线各占四张。先预测所有允许的退出完成后，两台能否同时交出整机。',
        '只停离线会得到A机四张、H机零张。', 7)
    if service == 'keep':
        add('交接前', '保留唯一推理副本，训练继续排队',
            '即使暂停A机全部工作，H机也交不出八张。保留两份仍在产生结果的任务。',
            '等经过验证的替代容量或更改训练计划。优先级不会改变物理数量。', 7)
        return result
    if check != 'ok':
        reason = ('必需算子只在H机验证过，A机尚不能列入可用训练节点。' if check=='kernel' else
                  '两台各自的单机训练通过，跨机通信小样本未通过。成组绑定也不能保证一次归约完成。')
        add('交接前', '暂不动运行中的任务',reason,'先排除整组无法运行的原因，再评估让卡。',4)
        return result
    add('交接前', '先算旧进程需要多少时间',
        '已核实独立的外部推理容量、异构训练兼容性、配额与两机拓扑。本例假设微调能在相同预算内安全保存，离线任务退出最慢。',
        f'离线任务需7秒钩子、5秒到安全边界、24秒提交、6秒退出。总计{transfer}秒，宽限期为{grace}秒。',8)
    if transfer>grace:
        add('交接前', '停止计划未通过预检',
            f'预计超过宽限期{transfer-grace}秒。这里尚未发出终止请求，故保留现有任务。',
            '重新规划预存进度、退出预算和重试策略。真正收到终止请求后不能依赖这项预检延长时间。',8)
        return result
    online='外部已接手'
    add('切流完成', '新请求已切走，旧流已结束',
        '替代服务已通过容量、模型版本和非空输出检查。原副本仍占用H机。批作业也已协调暂停补建。',
        '先确认旧流结束和保存条件，再开始计终止宽限时间。',7)
    add('终止后36秒', '检查点已提交，资源仍不能重用',
        '进入终止流程后的第36秒，最慢的一份工作刚提交进度。本例在第42秒才确认所有进程退出。',
        '核对旧作业停止补建、设备占用和节点资源记录。',8)
    cards={'A':'.'*8,'H':'.'*8}
    add('终止后50秒', '两台都已释放',
        '示例另等8秒才看到资源归还。两台各有八张健康整卡，本次队列许可、节点约束和组内成员下限都满足。',
        '这是本次观察到的时间。释放传播不计入应用自己的42秒，不能当成平台固定延迟。',6)
    cards={'A':'T'*8,'H':'T'*8}
    add('训练中', '两个Pod里的十六个进程完成更新',
        '检查两台各自的设备分配，按同一进程组核对会合、首轮通信和训练更新。假设第1100步检查点已完整提交。',
        '每次更新有16个进程，每个进程每次处理2个样本，累积2次，合计64个样本。',6)
    if failure=='none':
        result['outcome']='训练中'
        add('第1240步', '本次观察未发现中断',
            '推理由已验证的备用容量承担。本次观察在训练中结束，尚未证明能按期归还两台机器。',
            '训练结束后先核对最终保存和释放，再恢复推理、验证输出、交还流量，最后恢复离线任务。',7)
        return result
    older,current=save(1100),save(1200)
    if failure=='corrupt':
        current['data'][2]+='错误内容'
    chosen=newest([older,current])
    result.update(restore=chosen,replay_steps=INTERRUPT-chosen,lost_samples=(INTERRUPT-chosen)*SAMPLES)
    cards={'A':'.'*8,'H':'.'*7+('X' if failure=='missing' else '.')}
    add('第1240步后', '进程组中断，旧成员已退出',
        '本例确认原写入者已停止，旧分配已释放。第1200步的四片检查结果为“'+inspect(current)+'”。',
        f'最后有效版本为第{chosen}步，下次从第{chosen+1}步开始，下一样本位置{chosen*SAMPLES}。',9)
    if failure=='missing':
        result['outcome']='等待修复'
        add('恢复前', '文件能读，十六个成员凑不齐',
            'H机一张设备仍不健康。A机八张加H机七张，无法建立两个八卡worker，不能承诺恢复时间。',
            '检查设备健康、节点分配、通信小样本。不要把单机八卡作为未经验证的自动降级。',9)
        return result
    repeat=result['replay_steps']*SECONDS_PER_STEP
    result.update(outcome='已追平',catchup=90+repeat)
    cards={'A':'T'*8,'H':'T'*8}
    add('重新会合', f'从第{chosen}步的完整状态恢复',
        '假设两机已通过健康验证。排队、重建、加载和会合合计90秒，再核对优化器、学习率和下一批样本位置。',
        f"本轮要重算{result['replay_steps']}步，重放{result['lost_samples']}个样本位置。",9)
    add('回到第1240步',f'共用{90+repeat}秒追平故障前进度',
        f'每步2秒，重算耗时{repeat}秒，另有90秒恢复准备。把重放样本排除后，这段时间没有增加有效训练进度。',
        '核对新检查点可恢复性，复查服务预算和剩余排期。',9)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name,valid,default in [('service',SERVICES,'keep'),('check',CHECKS,'ok'),
                              ('grace',GRACES,45),('failure',FAILURES,'none')]:
        parser.add_argument('--'+name,choices=valid,type=type(default),default=default)
    parser.add_argument('--json',action='store_true')
    args=parser.parse_args()
    output=replay(args.service,args.check,args.grace,args.failure)
    if args.json:
        print(json.dumps(output,ensure_ascii=False,indent=2))
    else:
        for row in output['rows']:
            print(row['time'],row['title'])
            print(' ',row['explanation'])
            print(' ',row['evidence'])
        print('本轮结论',output['outcome'])
