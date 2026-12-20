"""Reproduce the synthetic step 418. No PyTorch, profiler, network or device needed."""
import argparse
import math


def union(ranges):
    """Total length covered by at least one half-open interval."""
    right = None
    duration = 0
    for a,b in sorted(ranges):
        if not (math.isfinite(a) and math.isfinite(b) and 0 <= a <= b):
            raise ValueError('区间必须满足0 ≤ 起点 ≤ 终点')
        duration += b-a if right is None else max(0,b-max(a,right))
        right = b if right is None else max(b,right)
    return duration


def overlap(compute,communication):
    return union(compute) + union(communication) - union(compute+communication)


def timeline(last_ready=21, transfer=3, kernel=2):
    # Local folding only. Other workers keep a fixed last-ready time in the shared clock.
    if not (0 < kernel <= 4 and last_ready >= 0 and transfer > 0 and math.isfinite(last_ready+transfer)):
        raise ValueError('请检查内核时长、其他进程就绪时刻与传输时间')
    shift = kernel-2
    forward = [(2,8+shift)]
    backward = [(8+shift,20+shift)]
    # Bucket zero is unchanged apart from its launch time. Bucket one serializes after it.
    b0 = (12+shift,17+shift)
    b1_start = 18+shift
    all_ready = max(last_ready,b1_start,b0[1])
    b1 = (b1_start,all_ready+transfer)
    comm = [b0,b1]
    backward_done = backward[0][1]
    update_start = max(backward_done,b1[1])
    return dict(backward_end=backward_done, local_start=b1_start,
                wait=all_ready-b1_start, wire=transfer,
                communication=union(comm), overlap=overlap(backward,comm),
                tail=update_start-backward_done, step=update_start+2,
                gpu_union=union(forward+backward+comm+[(update_start,update_start+2)]))


def roof(flops=4, hbm=2.4, l2=3.2, ms=2):
    """Decimal units: GFLOP, GB, ms. Rates are hypothetical ceilings in TFLOP/s and TB/s."""
    if not all(math.isfinite(x) and x>0 for x in (flops,hbm,l2,ms)):
        raise ValueError('工作量、流量与时间须为正的有限数')
    lower = max(flops/18,hbm/1.5,l2/4)
    if ms+1e-9 < lower:
        raise ValueError('时长突破题设下界，请先核对精度、流量和单位')
    return dict(tf_s=flops/ms, hbm_ai=flops/hbm, l2_ai=flops/l2,
                hbm_tb_s=hbm/ms, l2_tb_s=l2/ms, min_ms=lower,
                hbm_roof=min(18,1.5*flops/hbm), l2_roof=min(18,4*flops/l2))


def resident(regs):
    """Classroom bounds only: 256 threads, no shared-memory or subpartition constraint."""
    if regs not in (64,80,96):
        raise ValueError('本题只核对所列三个寄存器档位')
    blocks = min(2048//256,64//8,65536//(256*regs))
    return dict(blocks=blocks,warps=8*blocks,occupancy=8*blocks/64)


def rate(workers,ms,per_rank=32):
    if not all(math.isfinite(x) and x>0 for x in (workers,ms,per_rank)):
        raise ValueError('进程数、步时和有效批量必须为正的有限数')
    throughput = workers*per_rank*1000/ms
    if not math.isfinite(throughput):
        raise ValueError('吞吐超出表示范围，请核对毫秒单位')
    return throughput


def scale(mixed_ms=32):
    single_a,single_h = rate(1,22),rate(1,16)
    a,h = rate(8,26),rate(8,19)
    joint = rate(16,mixed_ms)
    # Separate groups run independent jobs, NOT a synchronized 16-way gradient update.
    return dict(A1=single_a,H1=single_h,A8=a,H8=h,joint=joint,
                a_eff=a/(8*single_a),h_eff=h/(8*single_h),
                independent=a+h,ratio=joint/(a+h),tie_ms=512000/(a+h))


def show(label,values):
    print(label, ' '.join(f'{k}={v:.4f}' for k,v in values.items()))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--last-ready',type=float,default=21,help='其余进程中最后一个准备好桶1的时刻，毫秒')
    p.add_argument('--transfer',type=float,default=3,help='桶1到齐后剩余通信，毫秒')
    p.add_argument('--kernel',type=float,default=2,help='只改本进程的前向目标核，毫秒')
    p.add_argument('--mixed-ms',type=float,default=32,help='独立的两机16卡假设步时，毫秒')
    a=p.parse_args(argv)
    if not all(math.isfinite(x) for x in vars(a).values()):
        p.error('请给有限数值')
    try:
        bounds=roof(ms=a.kernel)
        times=timeline(a.last_ready,a.transfer,a.kernel)
        rates=scale(a.mixed_ms)
    except ValueError as exc:
        p.error(str(exc))
    print('合成训练步418，时间为毫秒。只改一个进程，不联动最后一行的独立扩展实验。')
    show('rank0',times)
    show('roof',bounds)
    for count in (64,80,96):
        show(f'regs={count}',resident(count))
    print('独立扩展题，吞吐单位为有效样本/秒，eff和ratio均为比值。')
    show('scale',rates)


if __name__=='__main__':
    main()
