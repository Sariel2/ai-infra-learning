"""把下面三个函数改对。这个文件只用于练习，教学引擎不会导入它。"""
import argparse


def address(blocks, size, position):
    """已写位置对应哪个物理块的哪一格？"""
    return divmod(position, size)  # 故意漏了一步


def may_pick(cached, prompt, chosen):
    """完成本批计算后，允许选出下一个词元吗？三个参数都是长度。"""
    return cached >= prompt  # 没考虑缓存被清空后分批恢复


def new_outputs(history, sent):
    """history是当前完整输出，sent是已放进消息队列的项数。"""
    return history[-1:]  # 本轮没有进展时也发了上次的词元


def reference():
    def locate(blocks, size, position):
        logical, slot = divmod(position, size)
        return blocks[logical], slot
    return (locate, lambda cached,prompt,chosen: cached == prompt + chosen,
            lambda history,sent: history[sent:])


def assess(funcs):
    to_page, ready, send = funcs
    cases = [
        ("查块", to_page, ([0,2],2,2), (2,0)),
        ("查块", to_page, ([3,0,1],4,5), (0,1)),
        ("查块", to_page, ([1,0],4,3), (1,3)),
        ("选词", ready, (2,3,0), False),
        ("选词", ready, (3,3,0), True),
        ("选词", ready, (8,8,1), False),
        ("选词", ready, (9,8,1), True),
        ("选词", ready, (9,8,2), False),
        ("发送", send, ([],0), []),
        ("发送", send, ([2],1), []),
        ("发送", send, ([2,2],1), [2]),
        ("发送", send, ([2,2,3],1), [2,3]),
    ]
    successes = 0
    for name, f, args, want in cases:
        got = f(*args)
        if got == want and type(got) is type(want):
            successes += 1
        else:
            print(name, args, "得到", got, "期望", want)
    print(f"通过 {successes}/{len(cases)}")
    return successes == len(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer",action="store_true",help="用参考函数核对题目")
    args = parser.parse_args()
    ok = assess(reference() if args.answer else (address,may_pick,new_outputs))
    raise SystemExit(0 if ok else 1)
