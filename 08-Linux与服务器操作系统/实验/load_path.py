"""八卡节点启动耗时推演。仅用合成数字，不探测机器、不读权重。"""
import argparse
import math

# 假设按顺序做完每段。读取量是已选定路径上需要实际传输的字节数。
SCENES = {
    "local": ("本地冷读", 64, 0, 2, 2, 4, 2),
    "warm": ("本地再次读取", 4, 0, 2, 1, 4, 1),
    "share": ("共享路径，两台均分", 64, 0, 2, 2, 4, 2),
    "slow": ("等待主机处理", 4, 0, 2, 33, 4, 1),
    "pre": ("先等调度和挂载", 4, 32, 2, 1, 4, 1),
}
STAGES = ("启动前等待", "数据传输", "主机处理", "交给设备", "应用预热")


def estimate(case, local_gain=1, net_gain=1, host_gain=1):
    """gain为对应阶段速度倍率，结果以秒计。共享路径不经过本地数据盘。"""
    if case not in SCENES or not all(math.isfinite(x) and x > 0 for x in (local_gain,net_gain,host_gain)):
        raise ValueError("选择已有场景和正的有限倍率")
    name, transferred, wait, bandwidth, host, gpu, warmup = SCENES[case]
    path_gain = net_gain if case == "share" else local_gain
    parts = (wait, transferred/(bandwidth*path_gain), host/host_gain, gpu, warmup)
    total = sum(parts)
    return dict(case=name, stages=dict(zip(STAGES,parts)), total=total, transfer=transferred,
                app_rate=64/total, path_rate=transferred/total,
                active_rate=transferred/parts[1])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",choices=SCENES,default="warm")
    for opt in ("local","net","host"):
        parser.add_argument("--"+opt,dest=opt+"_gain",type=float,choices=(1,2,4),default=1)
    args=parser.parse_args()
    result=estimate(args.case,args.local_gain,args.net_gain,args.host_gain)
    for label,seconds in result["stages"].items():
        print(f"{label} {seconds:g} 秒")
    print(f"总计 {result['total']:g} 秒")
    for label,key in (("整窗应用处理","app_rate"),("整窗路径平均","path_rate"),("传输阶段实际","active_rate")):
        print(f"{label} {result[key]:.3f} GiB/s")
