"""One synthetic MLP, one process. Use separate runs for throughput, latency and tracing."""
import argparse
import math
import statistics
import time
from contextlib import contextmanager

BATCH = 32


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda', action='store_true', help='选用一个可见CUDA设备，失败不回退')
    parser.add_argument('--mode', choices=('throughput','latency','trace'), default='throughput')
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=5)
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= 10000 or not 0 <= args.warmup <= 1000:
        parser.error('步数应在1到10000之间，预热次数应在0到1000之间')
    if args.mode == 'trace' and not args.cuda:
        parser.error('trace模式使用CUDA的NVTX标记，请显式选择--cuda')
    return args


def summary(samples):
    # Nearest-rank percentile, with one-based ranks. A tiny sample is only illustrative.
    values = sorted(samples)
    return {'median_ms': statistics.median(values),
            'p95_ms': values[math.ceil(len(values)*.95)-1]}


def main(argv=None):
    args = arguments(argv)
    import torch
    if args.cuda and not torch.cuda.is_available():
        raise RuntimeError('未发现CUDA设备，未执行设备采样')
    device = torch.device('cuda' if args.cuda else 'cpu')
    torch.manual_seed(418)
    # Prepare samples and initialization on CPU first. No loader, I/O or traffic in the window.
    x = torch.randn(BATCH,512).to(device)
    y = torch.randn(BATCH,512).to(device)
    model = torch.nn.Sequential(torch.nn.Linear(512,1024),torch.nn.ReLU(),
                                torch.nn.Linear(1024,512)).to(device)
    opt = torch.optim.SGD(model.parameters(),lr=.01,foreach=False)
    tracing = False

    @contextmanager
    def mark(label):
        if tracing:
            torch.cuda.nvtx.range_push(label)
        try:
            yield
        finally:
            if tracing:
                torch.cuda.nvtx.range_pop()

    def step():
        with mark('train_step'):
            opt.zero_grad(set_to_none=True)
            with mark('forward'):
                loss = torch.nn.functional.mse_loss(model(x),y)
            with mark('backward'):
                loss.backward()
            with mark('update'):
                opt.step()
        return loss.detach()

    def sync():
        if args.cuda:
            torch.cuda.synchronize(device)

    for _ in range(args.warmup):
        step()
    sync()
    print('device',device,'torch',torch.__version__,'mode',args.mode,
          'warmup',args.warmup,'steps',args.steps,'batch',BATCH)
    if args.mode=='latency':
        walls,stream = [],[]
        if args.cuda:
            start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            end.record()
            sync()
        for _ in range(args.steps):
            tic = time.perf_counter()
            if args.cuda:
                start.record()
            loss = step()
            if args.cuda:
                end.record()
            sync()
            walls.append(1000*(time.perf_counter()-tic))
            if args.cuda:
                stream.append(start.elapsed_time(end))
        print('synchronized_wall',summary(walls))
        if stream:
            print('current_stream',summary(stream))
    else:
        tracing = args.mode=='trace'
        sync()
        tic = time.perf_counter()
        for _ in range(args.steps):
            loss = step()
        sync()
        seconds = time.perf_counter()-tic
        if tracing:
            print('NVTX steps',args.steps,'diagnostic run only')
        else:
            print('window_ms',seconds*1000,'samples_per_s',BATCH*args.steps/seconds)
    final = loss.item()
    if not math.isfinite(final):
        raise ArithmeticError('末步损失非有限值，请先核对数值')
    print('last_loss_before_update',final)


if __name__ == '__main__':
    main()
