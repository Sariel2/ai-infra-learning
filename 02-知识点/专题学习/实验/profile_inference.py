"""专题06。默认只复算合成题，显式选择torch或nvtx才运行本机小网络。"""
import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

ROWS, WIDTH, HIDDEN = 128, 512, 2048
STEPS = ("wait", "warmup", "probe_1", "probe_2")


def plan():
    """只用标准库，单位为微秒。两道时间题相互独立。"""
    total, project, activate, readout, mm = 90, 40, 15, 25, 35
    prev_end, other_end, api_start, api_end, start, finish = 140, 170, 180, 185, 190, 250
    return {
        "mode": "synthetic",
        "steps": STEPS,
        "mm_calls_per_shape": len(STEPS) - 2,
        "project_mac": ROWS * WIDTH * HIDDEN,
        "readout_mac": HIDDEN * WIDTH,
        "expected_shape": [1, WIDTH],
        "expected_value": 0.5,
        "cpu_self_us": {"probe_1": total - project - activate - readout,
                        "project": project - mm},
        "timeline_us": {"stream_gap": start - prev_end,
                        "before_api": api_start - prev_end, "api": api_end - api_start,
                        "after_api": start - api_end, "kernel": finish - start,
                        "both_streams_empty": start - max(prev_end, other_end)},
    }


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("plan", "torch", "nvtx"), default="plan")
    parser.add_argument("--cuda", action="store_true", help="仅在已分配的单个CUDA设备上运行")
    parser.add_argument("--stack", action="store_true", help="附加采集源码栈，可能含本地路径")
    parser.add_argument("--trace-dir", type=Path, help="在新目录中保存PyTorch时间线")
    args = parser.parse_args(argv)
    if args.mode == "plan" and args.cuda:
        parser.error("plan只做纸面预检，无需--cuda")
    if args.mode == "nvtx" and not args.cuda:
        parser.error("nvtx需要显式开启--cuda")
    if args.mode != "torch" and (args.stack or args.trace_dir):
        parser.error("--stack和--trace-dir仅适用于torch模式")
    if args.trace_dir and args.trace_dir.exists():
        parser.error("请使用尚不存在的新目录")
    if args.cuda:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not visible or "," in visible or visible == "-1":
            parser.error("请先确认调度器已为本进程设置CUDA_VISIBLE_DEVICES且只分配一张卡")
    return args


def forward(torch, tensors, mark, name):
    x, up, down = tensors
    with mark(name):
        with mark("project"):
            hidden = torch.mm(x, up)
        with mark("activate"):
            hidden = torch.relu(hidden)
        with mark("readout"):
            return torch.mm(hidden[-1:], down)


def torch_run(torch, tensors, args):
    p = torch.profiler
    activities = [p.ProfilerActivity.CPU]
    if args.cuda:
        if p.ProfilerActivity.CUDA not in p.supported_activities():
            raise RuntimeError("当前PyTorch无法采集CUDA活动，请核对构建版本与CUPTI")
        activities.append(p.ProfilerActivity.CUDA)

    def report(prof):
        groups = prof.key_averages(group_by_input_shape=True, group_by_stack_n=4 if args.stack else 0)
        print(groups.table(sort_by="self_cpu_time_total", row_limit=-1))
        if args.cuda:
            print(groups.table(sort_by="self_cuda_time_total", row_limit=10))
        if args.trace_dir:
            args.trace_dir.mkdir(mode=0o700)
            prof.export_chrome_trace(str(args.trace_dir / "trace.json"))

    with p.profile(activities=activities, record_shapes=True, with_stack=args.stack,
                   schedule=p.schedule(wait=1, warmup=1, active=2, repeat=1),
                   on_trace_ready=report) as prof:
        for label in STEPS:
            result = forward(torch, tensors, p.record_function, label)
            if args.cuda and label == "warmup":
                torch.cuda.synchronize()
            prof.step()
    return result


def nvtx_run(torch, tensors):
    # 前两次无NVTX标记，后两次各有独立的外层名称。不要嵌套PyTorch Profiler。
    for label in STEPS[:2]:
        forward(torch, tensors, nullcontext, label)
    torch.cuda.synchronize()
    for label in STEPS[2:]:
        result = forward(torch, tensors, torch.cuda.nvtx.range, label)
    torch.cuda.synchronize()
    return result


def main(argv=None):
    args = arguments(argv)
    if args.mode == "plan":
        print(json.dumps(plan(), indent=2))
        return
    if not args.cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("当前环境无法导入PyTorch，可不带参数运行离线预检") from exc
    if args.cuda and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise SystemExit("需要恰好一张可见CUDA设备，未回退到CPU")
    device = "cuda:0" if args.cuda else "cpu"
    print("torch", torch.__version__, "mode", args.mode, "device", device)
    with torch.inference_mode():
        x = torch.ones((ROWS, WIDTH), dtype=torch.float32, device=device)
        up = torch.full((WIDTH, HIDDEN), 1 / WIDTH, dtype=torch.float32, device=device)
        up[:, :HIDDEN // 2] = -1 / WIDTH
        down = torch.full((HIDDEN, WIDTH), 1 / HIDDEN, dtype=torch.float32, device=device)
        tensors = (x, up, down)
        result = torch_run(torch, tensors, args) if args.mode == "torch" else nvtx_run(torch, tensors)
        # 放在采集范围以外，避免把结果回传与检查算进readout。
        actual = result.cpu()
        torch.testing.assert_close(actual, torch.full((1, WIDTH), 0.5, dtype=torch.float32))
        print("checked", list(actual.shape), "value", actual[0, 0].item())


if __name__ == "__main__":
    main()
