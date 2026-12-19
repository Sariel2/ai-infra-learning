"""第4、5章，NumPy双精度手写两层网络。只计算合成的四行数据。"""
import numpy as np

X = np.array([[-1.], [0.], [0.], [1.]])
Y = np.array([[2.], [4.], [4.], [6.]])


def initial():
    return [np.array([[1., -1.]]), np.array([[.5, .5]]),
            np.array([[2.], [-2.]]), np.array([[3.]])]


def forward(params):
    a, c, v, b = params
    z = X @ a + c
    h = np.maximum(z, 0.)
    pred = h @ v + b
    assert pred.shape == Y.shape
    return float(((pred - Y) ** 2).mean() / 2), pred, h, z


def backward(params):
    _, pred, h, z = forward(params)
    dp = (pred - Y) / len(Y)
    dz = (dp @ params[2].T) * (z > 0)
    return [X.T @ dz, dz.sum(axis=0, keepdims=True),
            h.T @ dp, dp.sum(axis=0, keepdims=True)]


def check(params, eps=1e-5):
    # 检查初始点，微扰不能跨过ReLU折点。
    worst = 0.
    mask = forward(params)[3] > 0
    for p, analytic in zip(params, backward(params)):
        assert analytic.shape == p.shape
        for idx in np.ndindex(p.shape):
            old = p[idx]
            try:
                values = []
                for sign in (1, -1):
                    p[idx] = old + sign * eps
                    loss, _, _, z = forward(params)
                    if not np.array_equal(mask, z > 0) or np.any(z == 0):
                        raise ValueError("差分跨过激活边界")
                    values.append(loss)
            finally:
                p[idx] = old
            numeric = (values[0] - values[1]) / (2 * eps)
            worst = max(worst, abs(numeric - float(analytic[idx])))
    return worst


def step(params, lr=.1):
    return [p - lr * g for p, g in zip(params, backward(params))]


if __name__ == "__main__":
    params = initial()
    error = check(params)
    print("initial gradients", [g.tolist() for g in backward(params)])
    print("max abs error", error)
    assert error < 1e-8
    for t in range(101):
        if t in (0, 1, 2, 10, 50, 100):
            loss, pred, _, _ = forward(params)
            print(t, "loss", format(loss, ".10g"), "pred", pred.ravel().round(6))
        if t < 100:
            params = step(params)
