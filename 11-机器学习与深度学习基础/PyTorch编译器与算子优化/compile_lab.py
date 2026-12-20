"""Compare one training update under different PyTorch backends on synthetic data."""
import argparse
import statistics
import time


def sizes(text):
    values = [int(x) for x in text.split(',')]
    if any(n < 4 or n % 4 or n > 1048576 for n in values):
        raise argparse.ArgumentTypeError('每批选4至1048576之间的4的倍数')
    return values


def reference(broadcast=False):
    # Independent scalar calculation. Each four-row group has equal weight.
    x = (-1, 0, 0, 1)
    rows = [(a, 2*b+4) for a in x for b in (x if broadcast else [a])]
    def loss(w, b):
        return sum((w*a+b-y)**2 for a,y in rows)/(2*len(rows))
    dw = -sum(a*y for a,y in rows)/len(rows)
    db = -sum(y for _,y in rows)/len(rows)
    w,b = -dw/2,-db/2
    return (loss(0,0),dw,db,w,b,loss(w,b))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes', type=sizes, default=sizes('64,64,96,64,128'))
    p.add_argument('--backend', choices=['eager','fx','aot_eager','inductor'], default='eager')
    p.add_argument('--dynamic', choices=['static','auto','dynamic'], default='static')
    p.add_argument('--cuda', action='store_true')
    p.add_argument('--break-demo', action='store_true')
    p.add_argument('--fullgraph', action='store_true')
    p.add_argument('--broadcast', action='store_true')
    p.add_argument('--measure', type=int, default=0, help='每批额外重复的单步次数，默认不计时')
    args = p.parse_args()
    if args.backend == 'eager' and (args.break_demo or args.fullgraph):
        p.error('图捕获实验请选择 --backend fx、aot_eager 或 inductor')
    if args.broadcast and max(args.sizes)>512:
        p.error('错误广播会产生平方规模的结果，本演示限512行')
    if not 0 <= args.measure <= 10000:
        p.error('重复次数应在0至10000之间')

    import torch
    if args.cuda and not torch.cuda.is_available():
        raise RuntimeError('未发现可用CUDA设备，未运行GPU实验')
    device = torch.device('cuda' if args.cuda else 'cpu')
    dynamic = {'auto':None, 'static':False, 'dynamic':True}[args.dynamic]
    captured = []

    class Objective(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1, device=device, dtype=torch.float32)

        def forward(self, x, target):
            residual = self.linear(x) - target
            if args.break_demo:
                torch._dynamo.graph_break()
            return residual.square().mean()/2

    def inspect_fx(gm, inputs):
        captured.append(len(list(gm.graph.nodes)))
        print('FX fragment', len(captured))
        print(gm.code)
        return gm.forward

    model = Objective()
    opt = torch.optim.SGD(model.parameters(), lr=0.5, foreach=False)
    print('torch', torch.__version__, 'device', device, 'backend', args.backend,
          'shape policy', args.dynamic, 'target', 'flat' if args.broadcast else 'column')
    if args.backend == 'eager':
        runner = model
    else:
        runner = torch.compile(model, backend=inspect_fx if args.backend=='fx' else args.backend,
                               fullgraph=args.fullgraph, dynamic=dynamic)

    def sync():
        if args.cuda:
            torch.cuda.synchronize(device)

    def step():
        # The reset is outside the timer and outside the captured forward function.
        with torch.no_grad():
            model.linear.weight.zero_()
            model.linear.bias.zero_()
        if args.measure:
            sync()
            start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = runner(x,target)
        loss.backward()
        opt.step()
        elapsed = None
        if args.measure:
            sync()
            elapsed = (time.perf_counter()-start)*1000
        return loss.detach(),elapsed

    def verify(loss):
        with torch.no_grad():
            w,b = model.linear.weight,model.linear.bias
            # Validate the update with a fresh, uncompiled forward outside the timer.
            values = (loss,w.grad,b.grad,w,b,model(x,target))
            got = torch.stack([v.reshape(()) for v in values]).cpu()
            torch.testing.assert_close(got, torch.tensor(reference(args.broadcast),dtype=got.dtype),
                                       rtol=1e-5,atol=1e-5)
        return got.tolist()

    for j,n in enumerate(args.sizes,1):
        x = torch.tensor([-1.,0.,0.,1.],dtype=torch.float32,device=device).repeat(n//4).view(n,1)
        target = x*2+4
        if args.broadcast:
            target = target.flatten()
        before = len(captured)
        loss,first = step()
        print('call',j,'rows',n,'loss dw db w b next',verify(loss))
        if args.backend=='fx':
            print('new FX fragments',len(captured)-before)
        if args.measure:
            for _ in range(3):
                step()
            samples = []
            for _ in range(args.measure):
                loss,ms = step()
                samples.append(ms)
            verify(loss)
            print('call_ms',round(first,5),'repeat_median_ms',round(statistics.median(samples),5),
                  'repeats',len(samples))
    if args.broadcast:
        print('错误配对已复现。与正确列向量比较，检查dw及更新后的损失。')


if __name__ == '__main__':
    main()
