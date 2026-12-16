"""K07～K08 单线程教学引擎。每轮按提交顺序分配计算位置，共用一个物理块池。"""
import argparse
import json
from dataclasses import dataclass, field
from time import perf_counter

from mini_decoder import E, step
from paged_cache import Cache, Pool


@dataclass
class Request:
    name: str
    prompt: tuple
    limit: int
    cache: Cache
    outputs: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    selected_at: list = field(default_factory=list)
    high_water: int = 0  # 曾经计算到的最远位置（不含右端点）
    cancelled: bool = False

    @property
    def done(self):
        return self.cancelled or len(self.outputs) == self.limit

    def advance(self, count):
        """一次最多选择一个新词元。只在追上全部已知输入时选词。"""
        known = self.prompt + tuple(self.outputs)
        start = len(self.cache)
        end = start + count
        if self.done or count <= 0 or end > len(known):
            raise ValueError("不能计算超出已知序列的位置")
        replay = max(0, min(end, self.high_water) - start)
        for token in known[start:end]:
            logits = step(token, self.cache)
        self.high_water = max(self.high_water, end)
        if end == len(known):
            self.scores.append(logits)
            self.outputs.append(max(range(len(logits)), key=logits.__getitem__))
            self.selected_at.append(perf_counter())
        return replay

    def snapshot(self, action, work=0, replay=0):
        return dict(blocks=list(self.cache.blocks), cached=len(self.cache),
                    outputs=self.outputs.copy(), action=action, work=work,
                    replay=replay, done=self.done)


class Engine:
    """yield缺块则跳过，preempt优先为前面的请求腾出空间。每轮结束才释放完成者的块。"""
    def __init__(self, policy="yield", *, capacity=4, block_size=16, budget=64):
        if policy not in ("yield", "preempt") or type(budget) is not int or budget < 1:
            raise ValueError("策略须为yield或preempt，每轮预算须为正整数")
        self.pool = Pool(capacity, block_size)
        self.policy = policy
        self.budget = budget
        self.jobs = {}
        self.turn = 0

    def submit(self, name, prompt, limit=2):
        ids = tuple(prompt)
        if not isinstance(name, str) or not name or name in self.jobs:
            raise ValueError("请求名为空或已使用")
        if not ids or any(type(i) is not int or not 0 <= i < len(E) for i in ids):
            raise ValueError("输入需要至少一个合法词元")
        if type(limit) is not int or limit < 1:
            raise ValueError("输出长度须为正整数")
        if len(ids) + limit - 1 > self.pool.capacity * self.pool.block_size:
            raise ValueError("单条请求无法放入整个缓存池")
        job = Request(name, ids, limit, self.pool.cache())
        self.jobs[name] = job
        return job

    def cancel(self, name):
        job = self.jobs[name]
        if job.done:
            return False
        job.cancelled = True
        job.cache.clear()
        return True

    @property
    def pending(self):
        return any(not job.done for job in self.jobs.values())

    def tick(self):
        if not self.pending:
            raise StopIteration
        self.turn += 1
        jobs = list(self.jobs.values())
        states = {}
        for job in jobs:
            state = "cancelled" if job.cancelled else "finished" if job.done else "wait"
            states[job.name] = job.snapshot(state)
        left = self.budget
        for i, job in enumerate(jobs):
            if not left:
                break
            if job.done:
                continue
            old = len(job.cache)
            count = min(left, len(job.prompt) + len(job.outputs) - old)
            evicted = False
            if self.policy == "preempt":
                # 只回收排在自己后面、尚未在本轮执行的请求。保留它们的输出编号。
                for other in reversed(jobs[i + 1:]):
                    if job.cache.extra(count) <= self.pool.free_count:
                        break
                    if len(other.cache):
                        other.cache.clear()
                        states[other.name] = other.snapshot("evict")
                        evicted = True
            # 先前请求占着的块要到轮末才可能归还。能写多少就写多少。
            writable = (len(job.cache.blocks) + self.pool.free_count) * self.pool.block_size - old
            count = min(count, writable)
            if count:
                action = "resume" if old < job.high_water else "decode" if job.outputs else "prefill"
                replay = job.advance(count)
                left -= count
                states[job.name] = job.snapshot(action, count, replay)
            if evicted:
                break
        if left == self.budget:
            raise RuntimeError("本轮无进展，缓存不足。可取消一个请求或改用preempt重做实验")
        for job in jobs:
            if job.done:
                job.cache.clear()
        return dict(turn=self.turn, work=self.budget-left,
                    replay=sum(row["replay"] for row in states.values()), requests=states)

    def rounds(self):
        while self.pending:
            yield self.tick()


def pair(policy="yield", a=32, capacity=4, budget=64):
    engine = Engine(policy, capacity=capacity, budget=budget)
    engine.submit("A", [i % 4 for i in range(a)])
    engine.submit("B", [(i + 1) % 4 for i in range(17)])
    return engine


def demo(policy="yield", a=32, capacity=4):
    return list(pair(policy, a, capacity).rounds())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=["yield", "preempt"], default="yield")
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--a", type=int, default=32, help="A的输入长度")
    parser.add_argument("--budget", type=int, default=64)
    parser.add_argument("--cancel-b", type=int, help="在指定轮次结束后取消B")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        eng = pair(args.policy, args.a, args.capacity, args.budget)
        if args.cancel_b is not None and args.cancel_b < 1:
            raise ValueError("取消轮次须为正整数")
        total = repeated = 0
        for row in eng.rounds():
            total += row["work"]
            repeated += row["replay"]
            if args.json:
                print(json.dumps(row, ensure_ascii=False))
            else:
                print(f"轮{eng.turn} 处理{row['work']} 重算{row['replay']}")
                for name, s in row["requests"].items():
                    print(f"  {name} {s['action']} KV={s['cached']} 块={s['blocks']} 已选={s['outputs']}")
            if eng.turn == args.cancel_b:
                changed = eng.cancel("B")
                if not args.json:
                    print("  已取消B" if changed else "  B已结束")
        if not args.json:
            print(f"共处理{total}个位置，重算{repeated}个，空闲块{eng.pool.free_count}")
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
