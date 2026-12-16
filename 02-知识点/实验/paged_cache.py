"""K06 单线程教学实现。每个请求有一张块表，物理块由同一个池分配。"""
from heapq import heappop, heappush


class Pool:
    def __init__(self, capacity=4, block_size=16):
        if any(type(x) is not int or x <= 0 for x in (capacity, block_size)):
            raise ValueError("块数和每块位置数必须为正整数")
        self.capacity = capacity
        self.block_size = block_size
        self._pages = [[None] * block_size for _ in range(capacity)]
        self._free = list(range(capacity))  # 升序列表本身就是最小堆

    @property
    def free_count(self):
        return len(self._free)

    def cache(self):
        return Cache(self)

    def _take(self):
        if not self._free:
            raise MemoryError("没有空闲KV块")
        return heappop(self._free)

    def _release(self, block):
        # 清掉Python对象引用，池本身保留，供后续请求复用。
        self._pages[block][:] = [None] * self.block_size
        heappush(self._free, block)


class Cache:
    def __init__(self, pool):
        self._pool = pool
        self._blocks = []
        self._length = 0

    @property
    def blocks(self):
        """按请求中的先后顺序返回物理块号，拍快照时不暴露内部列表。"""
        return tuple(self._blocks)

    def __len__(self):
        return self._length

    def extra(self, n):
        """试算再写n个位置要新增几块，不预留空间。"""
        if type(n) is not int or n < 0:
            raise ValueError("新增位置数必须为非负整数")
        size = self._pool.block_size
        need = (self._length + n + size - 1) // size
        return need - len(self._blocks)

    def append(self, kv):
        logical, slot = divmod(self._length, self._pool.block_size)
        if slot == 0:
            # 申请失败时还没有改变表、数据和长度。
            self._blocks.append(self._pool._take())
        physical = self._blocks[logical]
        self._pool._pages[physical][slot] = kv
        self._length += 1

    def address(self, position):
        """仅查已写入的位置。逻辑位置与块号均从0开始。"""
        if type(position) is not int or not 0 <= position < self._length:
            raise IndexError("这个位置还没有可读的KV")
        logical, slot = divmod(position, self._pool.block_size)
        return self._blocks[logical], slot

    def __iter__(self):
        for position in range(self._length):
            physical, slot = self.address(position)
            yield self._pool._pages[physical][slot]

    def clear(self):
        for physical in self._blocks:
            self._pool._release(physical)
        self._blocks.clear()
        self._length = 0


def demo():
    from mini_decoder import forward, step

    pool = Pool(capacity=3, block_size=2)
    a, b = pool.cache(), pool.cache()
    step(0, a)
    step(1, a)
    step(3, b)
    scores = step(2, a)
    print("A的块表", a.blocks, "B的块表", b.blocks)
    print("A的位置", [a.address(i) for i in range(len(a))])
    assert scores == forward([0, 1, 2])[-1]

    # 用副本故意重现把B的数据读进A的后果，实际块池不受影响。
    wrong = list(a)[:2] + list(b)
    token = max(range(len(scores)), key=scores.__getitem__)
    print("选出ID", token, "追加1或2个位置需新块", a.extra(1), a.extra(2))
    expected = step(token, a)
    corrupted = step(token, wrong)
    for label, row in (("按块表读", expected), ("第三项读错", corrupted)):
        print(label, "[" + ", ".join(f"{x:.4f}" for x in row) + "]")
    assert expected == forward([0, 1, 2, token])[-1]
    assert expected != corrupted

    # 假设还需继续生成。A的两块都写满了，B还占着另一块。
    token = max(range(len(expected)), key=expected.__getitem__)
    try:
        step(token, a)
    except MemoryError as error:
        print(error, "A的有效长度", len(a))
    else:
        raise AssertionError("池满时不应再分配新块")
    b.clear()
    recovered = step(token, a)
    assert recovered == forward([0, 1, 2, 2, 2])[-1]
    print("重试后A的块表", a.blocks, "位置4的地址", a.address(4))
    a.clear()
    print("空闲块数", pool.free_count)


if __name__ == "__main__":
    demo()
