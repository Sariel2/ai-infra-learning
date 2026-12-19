"""One synthetic step. Never use real training data or publish raw profiler traces."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def expected(broadcast=False):
    # Compute with ordinary numbers, independently of PyTorch and its backward pass.
    xs = [-1, 0, 0, 1] * 16
    pairs = [(x, 2*z+4) for x in xs for z in (xs if broadcast else [x])]
    n = len(pairs)
    dw = -sum(x*y for x,y in pairs) / n
    db = -sum(y for _,y in pairs) / n
    def score(w, b):
        return sum((w*x+b-y)**2 for x,y in pairs)/(2*n)
    return [score(0,0), dw, db, -dw/2, -db/2, score(-dw/2, -db/2)]


def describe_graph(loss):
    # Keep objects alive while walking, including the nodes that share a child.
    queue, seen, names = [loss.grad_fn], set(), []
    while queue:
        node = queue.pop(0)
        if node is None or node in seen:
            continue
        seen.add(node)
        children = [child for child, _ in node.next_functions if child is not None]
        name = type(node).__name__
        names.append(name)
        print("node", name, "inputs", [type(c).__name__ for c in children])
        queue.extend(children)
    return names


def run(args):
    import torch
    from torch.profiler import profile, ProfilerActivity, record_function
    if args.cuda and not torch.cuda.is_available():
        raise RuntimeError("未检测到可用CUDA设备，未执行GPU实验")
    device = torch.device("cuda" if args.cuda else "cpu")
    x = torch.tensor([-1., 0., 0., 1.], device=device).repeat(16).view(-1, 1)
    y = 2*x + 4
    if args.broadcast:
        y = y.flatten()
    model = torch.nn.Linear(1, 1, device=device)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    opt = torch.optim.SGD(model.parameters(), lr=.5, foreach=False)
    print("torch", torch.__version__, "device", device, "synthetic only")
    print("x", tuple(x.shape), "stride", x.stride(), "target", tuple(y.shape))
    print("error_shape", tuple(torch.broadcast_shapes((len(x),1), y.shape)))

    def objective(inputs, target):
        return (model(inputs) - target).square().mean() / 2

    captured = []
    if args.capture:
        # Use the FX graph itself as the backend. This does not generate GPU code.
        def inspect_fx(graph_module, example_inputs):
            ops = [(n.op, n.name) for n in graph_module.graph.nodes]
            captured.append(ops)
            print("captured FX", ops)
            return graph_module.forward
        objective = torch.compile(objective, backend=inspect_fx, fullgraph=True)

    # Warm up both passes without updating the baseline parameters.
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        objective(x, y).backward()
    opt.zero_grad(set_to_none=True)
    names = describe_graph(objective(x, y))
    activities = [ProfilerActivity.CPU]
    if args.cuda:
        activities.append(ProfilerActivity.CUDA)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
    with profile(activities=activities, record_shapes=True, profile_memory=True) as prof:
        with record_function("lesson.forward"):
            loss = objective(x, y)
        with record_function("lesson.backward"):
            loss.backward()
        with record_function("lesson.step"):
            opt.step()
        if args.cuda:
            torch.cuda.synchronize()
    if args.cuda:
        print("allocated_before", start, "allocated_after", torch.cuda.memory_allocated(),
              "peak_allocated", torch.cuda.max_memory_allocated(),
              "reserved_after", torch.cuda.memory_reserved())
    with torch.no_grad():
        # The old scalar is retained. Re-evaluate in eager mode to test the new values.
        after = (model(x) - y).square().mean()/2
        fields = [loss, model.weight.grad, model.bias.grad, model.weight, model.bias, after]
        got = [z.item() for z in fields]
    print("old_loss dw db new_w new_b new_loss", *got)
    torch.testing.assert_close(torch.tensor(got), torch.tensor(expected(args.broadcast)),
                               rtol=1e-5, atol=1e-6)
    ops = {row.key: row.count for row in prof.key_averages()}
    print("events", {k:n for k,n in ops.items() if k.startswith('lesson.') or k in (
        'aten::linear','aten::addmm','aten::sub','aten::square','aten::mean',
        'aten::mm','aten::sum','aten::add_')})
    kernels = [evt for evt in prof.events() if evt.device_type.name == 'CUDA']
    if args.cuda:
        print("CUDA device events (including copies)", len(kernels))
        if not kernels:
            print("没有设备事件，请核对CUPTI与采样权限。不能据此认定GPU没有执行。")
    if args.trace:
        out = Path(args.trace)
        with TemporaryDirectory(dir=out.parent) as folder:
            temp = Path(folder)/'step.json'
            prof.export_chrome_trace(str(temp))
            with temp.open('rb') as src, out.open('xb') as dst:
                shutil.copyfileobj(src, dst)
        print("已输出本地轨迹，可能包含本机信息，不要公开上传。")
    return got, names, ops, captured


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="使用当前进程的默认可见GPU")
    parser.add_argument("--broadcast", action="store_true", help="故意把标签展平，检查错误梯度")
    parser.add_argument("--capture", action="store_true", help="显示Dynamo捕获的前向FX图，仍用原算子执行")
    parser.add_argument("--trace", type=Path, help="仅写入指定的新文件，保留在本机")
    options = parser.parse_args()
    if options.trace and (options.trace.exists() or options.trace.is_symlink()):
        parser.error("轨迹文件已存在，请使用新文件名")
    run(options)
