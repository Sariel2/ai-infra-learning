"""把mini_decoder最后一个位置的计算逐项打印出来。可选错位实验只改新位置。"""
from argparse import ArgumentParser
from math import exp, isclose, sqrt

from mini_decoder import E, forward, norm, rotate, step


def trace(ids, *, reset_last=False):
    """前面的位置照常调用step，最后一行展开算。reset_last模拟丢失位置偏移。"""
    if not ids or any(type(i) is not int or not 0 <= i < len(E) for i in ids):
        raise ValueError("输入至少一个词元，编号只能取0、1、2、3")
    cache = []
    for token in ids[:-1]:
        step(token, cache)

    position = 0 if reset_last else len(cache)
    x = E[ids[-1]]
    a, b = norm(x)
    query = rotate(a, 2*b, position)
    key = rotate(a, b, position)
    value = [2*a + 4*b, b]
    cache.append((key, value))

    dots = [query[0]*k[0] + query[1]*k[1] for k, _ in cache]
    scores = [d/sqrt(2) for d in dots]
    peak = max(scores)
    z = [exp(s-peak) for s in scores]
    denominator = sum(z)
    weights = [t/denominator for t in z]
    mix = [sum(w*v[j] for w, (_, v) in zip(weights, cache)) for j in range(2)]

    y = [x[j] + mix[j] for j in range(2)]
    h = norm(y)
    gate = [t/(1+exp(-t)) for t in h]
    ffn = [g*t for g, t in zip(gate, h)]
    residual = [u+t for u, t in zip(y, ffn)]
    out = norm(residual)
    logits = [out[0]*r + out[1]*s for r, s in E]
    return dict(position=position, cache=cache, x=x, normalized=[a, b],
                query=query, dots=dots, scores=scores, z=z, weights=weights,
                mix=mix, y=y, h=h, gate=gate, ffn=ffn, residual=residual,
                out=out, logits=logits)


def rounded(row):
    return [round(t, 4) for t in row]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ids", type=int, nargs="*",
                        metavar="ID", help="词元编号，省略时用0 1 2")
    args = parser.parse_args()
    ids = args.ids or [0, 1, 2]
    if any(i not in range(len(E)) for i in ids):
        parser.error("词元编号只能取0、1、2、3")
    result = trace(ids)
    reference = forward(ids)[-1]
    assert all(isclose(a, b, abs_tol=1e-12, rel_tol=0)
               for a, b in zip(result["logits"], reference))

    print("词元编号", ids, "末尾位置", result["position"])
    for p, (k, v) in enumerate(result["cache"]):
        print("位置", p, "K", rounded(k), "V", rounded(v))
    for name, row in result.items():
        if name not in ("position", "cache"):
            print(name, rounded(row))

    wrong = trace(ids, reset_last=True)
    for label, item in (("按实际位置", result), ("末尾误用位置0", wrong)):
        row = item["logits"]
        print(label, "权重", rounded(item["weights"]), "分数", rounded(row),
              "选中ID", row.index(max(row)))


if __name__ == "__main__":
    main()
