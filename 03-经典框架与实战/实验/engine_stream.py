"""两条本机事件流共用同一个CPU教学引擎。端口由系统分配，服务随实验关闭。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Queue
import sys
from threading import Thread
from time import perf_counter

from stream_bench import events

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02-知识点" / "实验"))
from tiny_engine import pair


def publish(engine, send, fault):
    """每个请求各记一个发送进度。重算不会增加已选词元的个数。"""
    sent = dict.fromkeys(engine.jobs, 0)
    trace = []
    for row in engine.rounds():
        trace.append(row)
        for name, state in row["requests"].items():
            if sent[name] is None:
                continue
            for token in state["outputs"][sent[name]:]:
                sent[name] += 1
                send(name, dict(id=name, seq=sent[name], token=token, turn=row["turn"]))
                if fault == "cancel" and name == "B" and sent[name] == 1:
                    engine.cancel(name)
        for name, job in engine.jobs.items():
            if job.done and sent[name] is not None:
                send(name, dict(id=name, finish="cancelled" if job.cancelled else "limit"))
                if not (fault == "cut" and name == "B"):
                    send(name, "[DONE]")
                send(name, None)
                sent[name] = None
    return trace


def listen(port, name, read_at):
    conn = HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        start = perf_counter()
        conn.request("GET", "/" + name)
        with conn.getresponse() as response:
            result = dict(http=response.status, tokens=[], turns=[], finish=None, done=False)
            arrivals = read_at
            for data in events(response):
                if data == "[DONE]":
                    result["done"] = True
                    break
                event = json.loads(data)
                if event["id"] != name:
                    raise ValueError("收到其他请求的数据")
                if "finish" in event:
                    result["finish"] = event["finish"]
                    continue
                if event["seq"] != len(arrivals) + 1:
                    raise ValueError("输出序号不连续")
                arrivals.append(perf_counter())
                result["tokens"].append(event["token"])
                result["turns"].append(event["turn"])
            result["first_ms"] = round(1000*(arrivals[0]-start),3) if arrivals else None
            result["gap_ms"] = [round(1000*(b-a),3) for a,b in zip(arrivals,arrivals[1:])]
            return result
    finally:
        conn.close()


def run(policy="preempt", fault="none", *, trace_times=False):
    engine = pair(policy)
    streams = {name:Queue() for name in engine.jobs}
    written = {name:[] for name in streams}
    read_at = {name:[] for name in streams}
    origin = perf_counter()
    ready = Queue()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            name = self.path[1:]
            if self.path not in ("/A","/B"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type","text/event-stream")
            self.end_headers()
            ready.put(name)
            while True:
                item = streams[name].get(timeout=8)
                if item is None:
                    return
                text = item if item == "[DONE]" else json.dumps(item)
                self.wfile.write(("data: "+text+"\n\n").encode())
                self.wfile.flush()
                if isinstance(item, dict) and "seq" in item:
                    written[name].append(perf_counter())

    with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
        loop = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        loop.start()
        try:
            with ThreadPoolExecutor(2) as clients:
                readers = {n:clients.submit(listen,server.server_port,n,read_at[n]) for n in streams}
                try:
                    if {ready.get(timeout=8) for _ in streams} != set(streams):
                        raise RuntimeError("两条连接未按计划建立")
                    trace = publish(engine,lambda name,item:streams[name].put(item),fault)
                finally:
                    for stream in streams.values():
                        stream.put(None)
                received = {n:f.result() for n,f in readers.items()}
        finally:
            server.shutdown()
            loop.join()
    for name, result in received.items():
        job = engine.jobs[name]
        if (job.outputs != result["tokens"] or
                not len(job.selected_at) == len(written[name]) == len(read_at[name]) == len(job.outputs)):
            raise RuntimeError(name + "的计算、发送和接收记录不相符")
        if trace_times:
            result["trace_ms"] = [
                [round(1000*(x-origin),3) for x in trio]
                for trio in zip(job.selected_at, written[name], read_at[name])]
    return trace, received, engine.pool.free_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy",choices=["yield","preempt"],default="preempt")
    parser.add_argument("--trace", action="store_true", help="打印每项选出、写完和读到的时刻")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cut-b", action="store_true", help="省略B的流结束标记")
    group.add_argument("--cancel-b", action="store_true", help="发送B的第一项到队列后取消计算")
    args = parser.parse_args()
    mode = "cut" if args.cut_b else "cancel" if args.cancel_b else "none"
    rows,data,free = run(args.policy,mode,trace_times=args.trace)
    for name,r in data.items():
        print(name, json.dumps(r,ensure_ascii=False))
    print("每轮处理", [r["work"] for r in rows], "空闲块",free)
