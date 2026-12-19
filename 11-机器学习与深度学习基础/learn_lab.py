"""四条合成记录的训练实验。只用标准库，所有时间标签都以秒为单位。"""
import argparse
from math import sqrt

SAMPLES = ((-1., 2.), (0., 4.), (0., 4.), (1., 6.))


def evaluate(w, b, samples=SAMPLES):
    errors = [w * x + b - y for x, y in samples]
    n = len(errors)
    loss = sum(r*r for r in errors) / (2*n)
    dw = sum(x*r for (x, _), r in zip(samples, errors)) / n
    return loss, dw, sum(errors)/n


class Value:
    """每条边保留一个父节点和该边的局部导数。只实现本题用到的标量运算。"""
    def __init__(self, data, parents=()):
        self.data, self.parents, self.grad = float(data), parents, 0.

    def __add__(self, rhs):
        rhs = rhs if isinstance(rhs, Value) else Value(rhs)
        return Value(self.data + rhs.data, ((self, 1.), (rhs, 1.)))

    def __mul__(self, rhs):
        rhs = rhs if isinstance(rhs, Value) else Value(rhs)
        return Value(self.data * rhs.data, ((self, rhs.data), (rhs, self.data)))

    def relu(self):
        return Value(max(self.data, 0.), ((self, float(self.data > 0)),))

    def backward(self):
        order, seen = [], set()

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            node.grad = 0.
            for parent, _ in node.parents:
                visit(parent)
            order.append(node)

        visit(self)
        self.grad = 1.
        for node in reversed(order):
            for parent, local in node.parents:
                parent.grad += node.grad * local


def network(params=(1., -1., .5, .5, 2., -2., 3.)):
    a1, a2, c1, c2, v1, v2, b = nodes = list(map(Value, params))
    loss = Value(0.)
    for x, y in SAMPLES:
        left, right = (a1*x + c1).relu(), (a2*x + c2).relu()
        err = left*v1 + right*v2 + b + (-y)
        loss = loss + err*err
    loss = loss * (1/(2*len(SAMPLES)))
    loss.backward()
    return loss.data, [p.grad for p in nodes]


def train(method="sgd", lr=.5, steps=20, decay=0.):
    """四行一次更新。AdamW只衰减斜率，用于隔离参数组设置的效果。"""
    if method not in ("sgd", "momentum", "adam", "adamw"):
        raise ValueError("未知优化器")
    if decay and method != "adamw":
        raise ValueError("本实验仅AdamW开启衰减")
    p, m, v = [0., 0.], [0., 0.], [0., 0.]
    for t in range(steps+1):
        loss, dw, db = evaluate(*p)
        yield t, *p, loss, dw, db
        if t == steps:
            break
        for j, grad in enumerate((dw, db)):
            delta = grad
            if method == "momentum":
                m[j] = .9*m[j] + grad
                delta = m[j]
            if method in ("adam", "adamw"):
                m[j] = .9*m[j] + .1*grad
                v[j] = .999*v[j] + .001*grad*grad
                m_hat = m[j] / (1-.9**(t+1))
                v_hat = v[j] / (1-.999**(t+1))
                delta = m_hat / (sqrt(v_hat) + 1e-8)
            if method == "adamw" and j == 0:
                p[j] *= 1 - lr*decay
            p[j] -= lr*delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=.5)
    parser.add_argument("--method", choices=["sgd", "momentum", "adam", "adamw"], default="sgd")
    parser.add_argument("--decay", type=float, default=0.)
    args = parser.parse_args()
    if not (0 <= args.steps <= 100 and 0 < args.lr <= 3 and 0 <= args.decay <= 1):
        parser.error("请设0至100步、正学习率不超过3、衰减在0和1之间")
    if args.method != "adamw" and args.decay:
        parser.error("非零衰减请选adamw")
    print("step w b loss dw db")
    for t, *values in train(**vars(args)):
        print(t, *(f"{n:.9g}" for n in values))
    loss, grads = network()
    print("independent MLP check", loss, grads)


if __name__ == "__main__":
    main()
